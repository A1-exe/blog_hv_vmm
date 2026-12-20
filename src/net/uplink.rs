//! Connection from the fuzzing OS to `fuzz-collect`: UDP over IPv4 over Ethernet.
//!
//! Both computers sit on one network, so packets need no router. The fuzzing OS has a
//! fixed address. It finds the collector's network card with ARP, and it answers ARP
//! requests for its own address. It ignores all other traffic.

use super::report::{Body, MAX_PACKET, Origin, Packet, Sender, Text};

/// Largest Ethernet frame, without its checksum.
pub const MAX_FRAME: usize = 1514;
/// Ethernet, IPv4, and UDP headers.
const UDP_AT: usize = 14 + 20 + 8;
const _: () = assert!(UDP_AT + MAX_PACKET <= MAX_FRAME);

const BROADCAST: [u8; 6] = [0xFF; 6];
const TYPE_IPV4: u16 = 0x0800;
const TYPE_ARP: u16 = 0x0806;
const PROTOCOL_UDP: u8 = 17;

/// A network card that never blocks.
pub trait NetworkCard {
    fn mac(&self) -> [u8; 6];
    /// Queue a frame. Returns `false` if the card has no room.
    fn send(&mut self, frame: &[u8]) -> bool;
    /// Copy the next received frame to `frame`. Returns its length.
    fn receive(&mut self, frame: &mut [u8; MAX_FRAME]) -> Option<usize>;
}

/// Addresses that a run uses, from its configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Addresses {
    pub own: [u8; 4],
    pub collector: [u8; 4],
    /// UDP port on both computers.
    pub port: u16,
}

impl Addresses {
    pub const SIZE: usize = 10;

    pub fn encode(&self) -> [u8; Self::SIZE] {
        let mut bytes = [0; Self::SIZE];
        bytes[..4].copy_from_slice(&self.own);
        bytes[4..8].copy_from_slice(&self.collector);
        bytes[8..].copy_from_slice(&self.port.to_le_bytes());
        bytes
    }

    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let bytes: &[u8; Self::SIZE] = bytes.try_into().ok()?;
        Some(Self {
            own: bytes[..4].try_into().unwrap(),
            collector: bytes[4..8].try_into().unwrap(),
            port: u16::from_le_bytes([bytes[8], bytes[9]]),
        })
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Frame<'a> {
    /// Someone asks for the owner of an address.
    ArpRequest { mac: [u8; 6], ip: [u8; 4], wanted: [u8; 4] },
    /// `mac` owns `ip`.
    ArpReply { mac: [u8; 6], ip: [u8; 4] },
    Udp { from: [u8; 4], to: [u8; 4], port: u16, data: &'a [u8] },
}

fn be16(bytes: &[u8], at: usize) -> u16 {
    u16::from_be_bytes([bytes[at], bytes[at + 1]])
}

/// Sum that IPv4 puts over its header.
fn ip_checksum(header: &[u8]) -> u16 {
    let mut sum: u32 = header.chunks(2).map(|pair| be16(pair, 0) as u32).sum();
    while sum > 0xFFFF {
        sum = (sum & 0xFFFF) + (sum >> 16);
    }
    !(sum as u16)
}

impl<'a> Frame<'a> {
    fn parse(frame: &'a [u8]) -> Option<Self> {
        let (header, body) = frame.split_at_checked(14)?;
        match be16(header, 12) {
            TYPE_ARP => {
                // Ethernet (1), IPv4, and the lengths of both kinds of address.
                let body = body.get(..28).filter(|b| b.starts_with(&[0, 1, 8, 0, 6, 4]))?;
                let mac = body[8..14].try_into().unwrap();
                let ip = body[14..18].try_into().unwrap();
                match be16(body, 6) {
                    1 => Some(Self::ArpRequest { mac, ip, wanted: body[24..].try_into().unwrap() }),
                    2 => Some(Self::ArpReply { mac, ip }),
                    _ => None,
                }
            }
            TYPE_IPV4 => {
                let header_len = (*body.first()? & 0xF) as usize * 4;
                if body[0] >> 4 != 4 || header_len < 20 || body.len() < header_len {
                    return None;
                }
                let (header, _) = body.split_at(header_len);
                let packet = body.get(header_len..be16(header, 2) as usize)?;
                // Nothing in this protocol gets fragmented.
                let fragment = be16(header, 6) & 0x3FFF != 0;
                if ip_checksum(header) != 0 || fragment || header[9] != PROTOCOL_UDP {
                    return None;
                }
                let len = be16(packet.get(..8)?, 4) as usize;
                Some(Self::Udp {
                    from: header[12..16].try_into().unwrap(),
                    to: header[16..20].try_into().unwrap(),
                    port: be16(packet, 2),
                    data: packet.get(8..len)?,
                })
            }
            _ => None,
        }
    }
}

fn ethernet(frame: &mut [u8; MAX_FRAME], to: [u8; 6], from: [u8; 6], kind: u16) {
    frame[..6].copy_from_slice(&to);
    frame[6..12].copy_from_slice(&from);
    frame[12..14].copy_from_slice(&kind.to_be_bytes());
}

/// Where the fuzzing OS sends its reports.
pub struct Uplink<C> {
    card: C,
    addresses: Addresses,
    collector_mac: Option<[u8; 6]>,
    /// When the last ARP request went out.
    asked: Option<u64>,
    /// Time after which an unanswered packet goes out again.
    resend_after: u64,
    sender: Sender,
}

impl<C: NetworkCard> Uplink<C> {
    pub fn new(card: C, addresses: Addresses, session: u64, resend_after: u64) -> Self {
        let origin = Origin { machine: card.mac(), session };
        let sender = Sender::new(origin);
        Self { card, addresses, collector_mac: None, asked: None, resend_after, sender }
    }

    /// Whether the uplink can take another report.
    pub fn is_idle(&self) -> bool {
        self.sender.is_idle()
    }

    pub fn start_report(&mut self, fill: impl FnOnce(&mut Text)) {
        self.sender.start(fill);
    }

    /// Send text that may get lost. Without a known collector, nothing happens.
    pub fn send_stats(&mut self, fill: impl FnOnce(&mut Text)) {
        let Some(mac) = self.collector_mac else { return };
        let mut room = [0; super::report::PART_SIZE];
        let mut text = Text::new(&mut room);
        fill(&mut text);
        let mut packet = [0; MAX_PACKET];
        let body = Body::Stats(text.as_bytes());
        let len = Packet { origin: self.sender.origin(), body }.write(&mut packet);
        send_udp(&mut self.card, &self.addresses, mac, &packet[..len]);
    }

    /// Handle what arrived and send what is due. This never waits.
    pub fn poll(&mut self, now: u64) {
        let mut frame = [0; MAX_FRAME];
        while let Some(len) = self.card.receive(&mut frame) {
            self.receive(len, &mut frame);
        }
        let Some(mac) = self.collector_mac else {
            let waiting = self.asked.is_some_and(|at| now.wrapping_sub(at) < self.resend_after);
            if !waiting && self.send_arp(1, BROADCAST, [0; 6], self.addresses.collector) {
                self.asked = Some(now);
            }
            return;
        };
        let (card, addresses) = (&mut self.card, &self.addresses);
        let tries = self
            .sender
            .poll(now, self.resend_after, |packet| send_udp(card, addresses, mac, packet));
        // Another computer may have taken the collector's address since the last answer.
        if tries.is_some_and(|tries| tries % 16 == 0) {
            self.send_arp(1, BROADCAST, [0; 6], self.addresses.collector);
        }
    }

    fn receive(&mut self, len: usize, frame: &mut [u8; MAX_FRAME]) {
        let Addresses { own, collector, port } = self.addresses;
        match Frame::parse(&frame[..len]) {
            Some(Frame::ArpRequest { mac, ip, wanted }) if wanted == own => {
                self.send_arp(2, mac, mac, ip);
            }
            Some(Frame::ArpReply { mac, ip }) if ip == collector => self.collector_mac = Some(mac),
            Some(Frame::Udp { from, to, port: to_port, data })
                if (from, to, to_port) == (collector, own, port) =>
            {
                self.sender.receive(data);
            }
            _ => {}
        }
    }

    /// Send an ARP request (1) or reply (2).
    fn send_arp(&mut self, operation: u8, to: [u8; 6], target: [u8; 6], ip: [u8; 4]) -> bool {
        let own = self.card.mac();
        // Ethernet frames hold at least 60 bytes.
        let mut frame = [0; MAX_FRAME];
        ethernet(&mut frame, to, own, TYPE_ARP);
        frame[14..22].copy_from_slice(&[0, 1, 8, 0, 6, 4, 0, operation]);
        frame[22..28].copy_from_slice(&own);
        frame[28..32].copy_from_slice(&self.addresses.own);
        frame[32..38].copy_from_slice(&target);
        frame[38..42].copy_from_slice(&ip);
        self.card.send(&frame[..60])
    }
}

fn send_udp(
    card: &mut impl NetworkCard,
    addresses: &Addresses,
    to: [u8; 6],
    data: &[u8],
) -> bool {
    let mut frame = [0; MAX_FRAME];
    ethernet(&mut frame, to, card.mac(), TYPE_IPV4);
    let ip_len = (20 + 8 + data.len()) as u16;
    let header = &mut frame[14..34];
    // Version and header size, then "do not fragment" and the time to live.
    (header[0], header[6], header[8], header[9]) = (0x45, 0x40, 64, PROTOCOL_UDP);
    header[2..4].copy_from_slice(&ip_len.to_be_bytes());
    header[12..16].copy_from_slice(&addresses.own);
    header[16..20].copy_from_slice(&addresses.collector);
    let checksum = ip_checksum(header);
    header[10..12].copy_from_slice(&checksum.to_be_bytes());
    frame[34..36].copy_from_slice(&addresses.port.to_be_bytes());
    frame[36..38].copy_from_slice(&addresses.port.to_be_bytes());
    // A UDP checksum of 0 means none. Ethernet's own checksum covers the frame.
    frame[38..40].copy_from_slice(&(ip_len - 20).to_be_bytes());
    frame[UDP_AT..][..data.len()].copy_from_slice(data);
    card.send(&frame[..(UDP_AT + data.len()).max(60)])
}

#[cfg(test)]
mod tests {
    extern crate std;

    use core::fmt::Write;
    use std::{collections::VecDeque, vec::Vec};

    use super::*;

    const OWN_MAC: [u8; 6] = [2, 0, 0, 0, 0, 1];
    const HOST_MAC: [u8; 6] = [2, 0, 0, 0, 0, 2];
    const ADDRESSES: Addresses =
        Addresses { own: [10, 0, 2, 15], collector: [10, 0, 2, 2], port: 8437 };

    #[derive(Default)]
    struct Card {
        sent: Vec<Vec<u8>>,
        arrived: VecDeque<Vec<u8>>,
    }

    impl NetworkCard for &mut Card {
        fn mac(&self) -> [u8; 6] {
            OWN_MAC
        }

        fn send(&mut self, frame: &[u8]) -> bool {
            self.sent.push(frame.to_vec());
            true
        }

        fn receive(&mut self, frame: &mut [u8; MAX_FRAME]) -> Option<usize> {
            let next = self.arrived.pop_front()?;
            frame[..next.len()].copy_from_slice(&next);
            Some(next.len())
        }
    }

    /// A frame from the collector's side, built by the code under test with the roles swapped.
    fn from_host(build: impl FnOnce(&mut Uplink<&mut Card>)) -> Vec<u8> {
        let mut card = Card::default();
        let swapped = Addresses { own: ADDRESSES.collector, collector: ADDRESSES.own, port: 8437 };
        build(&mut Uplink::new(&mut card, swapped, 0, 1));
        let mut frame = card.sent.pop().unwrap();
        // The fake card always has the fuzzer's address.
        frame[6..12].copy_from_slice(&HOST_MAC);
        if be16(&frame, 12) == TYPE_ARP {
            frame[22..28].copy_from_slice(&HOST_MAC);
        }
        frame
    }

    #[test]
    fn reports_wait_for_the_collector_s_address() {
        let mut card = Card::default();
        let mut uplink = Uplink::new(&mut card, ADDRESSES, 5, 10);
        uplink.start_report(|text| text.write_str("crash").unwrap());
        uplink.send_stats(|text| text.write_str("lost").unwrap());
        for now in 0..15 {
            uplink.poll(now);
        }
        // Two ARP requests, at 0 and at 10.
        assert_eq!(uplink.card.sent.len(), 2);
        let request = Frame::ArpRequest { mac: OWN_MAC, ip: ADDRESSES.own, wanted: ADDRESSES.collector };
        assert_eq!(Frame::parse(&uplink.card.sent[0]), Some(request));
        let request = Frame::ArpRequest { mac: OWN_MAC, ip: ADDRESSES.own, wanted: ADDRESSES.collector };

        let reply = from_host(|host| {
            host.send_arp(2, OWN_MAC, OWN_MAC, ADDRESSES.own);
        });
        uplink.card.arrived.push_back(reply);
        uplink.poll(15);
        let sent = uplink.card.sent.last().unwrap().clone();
        assert_eq!(sent[..6], HOST_MAC);
        let Some(Frame::Udp { from, to, port, data }) = Frame::parse(&sent) else { panic!() };
        assert_eq!((from, to, port), (ADDRESSES.own, ADDRESSES.collector, 8437));
        let Some(Packet { origin, body: Body::Part(part) }) = Packet::parse(data) else { panic!() };
        assert_eq!((part.report, part.data, origin.machine), (0, &b"crash"[..], OWN_MAC));

        let ack = |origin| {
            let mut packet = [0; MAX_PACKET];
            let len = Packet { origin, body: Body::Ack { report: 0, index: 0 } }.write(&mut packet);
            from_host(|host| {
                let addresses = host.addresses;
                send_udp(&mut host.card, &addresses, OWN_MAC, &packet[..len]);
            })
        };
        let mut damaged = ack(origin);
        damaged[20] ^= 1; // the IPv4 header, so its checksum fails
        uplink.card.arrived.push_back(damaged);
        uplink.poll(16);
        assert!(!uplink.is_idle());
        uplink.card.arrived.push_back(ack(origin));
        uplink.poll(17);
        assert!(uplink.is_idle());
        uplink.start_report(|text| text.write_str("next").unwrap());
        for now in 0..16 {
            uplink.poll(17 + now * 10);
        }
        // The collector stays silent, so the uplink asks who has its address now.
        assert_eq!(Frame::parse(uplink.card.sent.last().unwrap()), Some(request));

        uplink.send_stats(|text| text.write_str("execs=1").unwrap());
        let Some(Frame::Udp { data, .. }) = Frame::parse(uplink.card.sent.last().unwrap()) else {
            panic!()
        };
        assert!(matches!(Packet::parse(data), Some(Packet { body: Body::Stats(b"execs=1"), .. })));
    }

    #[test]
    fn answers_arp_only_for_its_own_address() {
        let mut card = Card::default();
        let mut uplink = Uplink::new(&mut card, ADDRESSES, 5, 10);
        uplink.asked = Some(0);
        for (wanted, answers) in [([10, 0, 2, 99], 0), (ADDRESSES.own, 1)] {
            let request = from_host(|host| {
                host.send_arp(1, BROADCAST, [0; 6], wanted);
            });
            uplink.card.arrived.push_back(request);
            uplink.poll(1);
            assert_eq!(uplink.card.sent.len(), answers);
        }
        let reply = Frame::ArpReply { mac: OWN_MAC, ip: ADDRESSES.own };
        assert_eq!(Frame::parse(&uplink.card.sent[0]), Some(reply));
        assert_eq!(uplink.card.sent[0][..6], HOST_MAC);
    }

    #[test]
    fn survives_every_cut_and_flipped_frame() {
        let packet = [7; 40];
        let good = from_host(|host| {
            let addresses = host.addresses;
            send_udp(&mut host.card, &addresses, OWN_MAC, &packet);
        });
        assert!(matches!(Frame::parse(&good), Some(Frame::Udp { data, .. }) if data == packet));
        for len in 0..good.len() {
            let _ = Frame::parse(&good[..len]);
            for bit in 0..8 {
                let mut bad = good.clone();
                bad[len] ^= 1 << bit;
                let _ = Frame::parse(&bad);
            }
        }
    }

    #[test]
    fn addresses_survive_a_round_trip() {
        assert_eq!(Addresses::decode(&ADDRESSES.encode()), Some(ADDRESSES));
        assert_eq!(Addresses::decode(&[0; 9]), None);
    }
}
