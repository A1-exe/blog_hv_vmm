//! Packets between the fuzzing OS and `fuzz-collect`, and the logic that resends them.
//!
//! The fuzzing OS sends statistics without confirmation. A report about a crash, or about
//! another input worth keeping, travels in numbered parts. The sender repeats a part until
//! the collector confirms it, and only then sends the next one. It never waits: the caller
//! polls it between two fuzz runs.
//!
//! Nothing here is encrypted or signed, so this belongs on an isolated network.

/// Starts the first line of each report and of the statistics. The snapshot's name follows.
/// The other lines are those that the fuzzing OS prints on its serial port.
pub const SNAPSHOT_LABEL: &str = "[SNAPSHOT] ";

const MAGIC: [u8; 4] = *b"BHR1";
const HEADER: usize = 32;
/// Text in one packet. With all headers, it stays below Ethernet's limit of 1500 bytes.
pub const PART_SIZE: usize = 1024;
pub const MAX_PACKET: usize = HEADER + PART_SIZE;
/// Longest report: an input of 4096 bytes in hexadecimal, the guest's own report, and the
/// registers.
pub const MAX_REPORT: usize = 24 * 1024;

/// Sender of a packet. The session tells two boots of one machine apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Origin {
    /// Address of the machine's network card.
    pub machine: [u8; 6],
    pub session: u64,
}

/// One part of a report. Reports count from 0 within a session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Part<'a> {
    pub report: u32,
    pub index: u16,
    /// Number of parts in this report.
    pub count: u16,
    pub data: &'a [u8],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Body<'a> {
    /// Text that may get lost.
    Stats(&'a [u8]),
    Part(Part<'a>),
    /// The collector has this part.
    Ack { report: u32, index: u16 },
    /// The collector lacks earlier parts of this report, because it was restarted.
    Restart { report: u32 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Packet<'a> {
    pub origin: Origin,
    pub body: Body<'a>,
}

impl<'a> Packet<'a> {
    /// Write the packet to `to`, which holds at least `MAX_PACKET` bytes. Returns its
    /// length. Data beyond `PART_SIZE` gets lost.
    pub fn write(&self, to: &mut [u8]) -> usize {
        let (kind, report, index, count, data) = match self.body {
            Body::Stats(text) => (1u16, 0, 0, 0, text),
            Body::Part(p) => (2, p.report, p.index, p.count, p.data),
            Body::Ack { report, index } => (3, report, index, 0, &[][..]),
            Body::Restart { report } => (4, report, 0, 0, &[][..]),
        };
        let data = &data[..data.len().min(PART_SIZE)];
        to[..4].copy_from_slice(&MAGIC);
        to[4..6].copy_from_slice(&kind.to_le_bytes());
        to[6..12].copy_from_slice(&self.origin.machine);
        to[12..20].copy_from_slice(&self.origin.session.to_le_bytes());
        to[20..24].copy_from_slice(&report.to_le_bytes());
        to[24..26].copy_from_slice(&index.to_le_bytes());
        to[26..28].copy_from_slice(&count.to_le_bytes());
        to[28..32].copy_from_slice(&(data.len() as u32).to_le_bytes());
        to[HEADER..][..data.len()].copy_from_slice(data);
        HEADER + data.len()
    }

    /// Read a packet. Returns `None` for anything malformed, because any computer on the
    /// network can send one.
    pub fn parse(bytes: &'a [u8]) -> Option<Self> {
        let (header, rest) = bytes.split_first_chunk::<HEADER>()?;
        let u16_at = |at: usize| u16::from_le_bytes([header[at], header[at + 1]]);
        let u32_at = |at: usize| u32::from_le_bytes(header[at..at + 4].try_into().unwrap());
        let len = u32_at(28) as usize;
        if header[..4] != MAGIC || len > PART_SIZE {
            return None;
        }
        // Ethernet pads short frames, so more bytes may follow.
        let data = rest.get(..len)?;
        let (report, index, count) = (u32_at(20), u16_at(24), u16_at(26));
        let body = match u16_at(4) {
            1 => Body::Stats(data),
            2 if index < count && count as usize <= MAX_REPORT.div_ceil(PART_SIZE) => {
                // Every part but the last is full, so a part's place follows from its index.
                if len != PART_SIZE && index + 1 != count {
                    return None;
                }
                Body::Part(Part { report, index, count, data })
            }
            3 => Body::Ack { report, index },
            4 => Body::Restart { report },
            _ => return None,
        };
        let machine = header[6..12].try_into().unwrap();
        let session = u64::from_le_bytes(header[12..20].try_into().unwrap());
        Some(Self { origin: Origin { machine, session }, body })
    }
}

/// Text with a fixed capacity. What does not fit gets lost.
pub struct Text<'a> {
    bytes: &'a mut [u8],
    len: usize,
}

impl<'a> Text<'a> {
    pub fn new(bytes: &'a mut [u8]) -> Self {
        Self { bytes, len: 0 }
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes[..self.len]
    }
}

impl core::fmt::Write for Text<'_> {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        let room = &mut self.bytes[self.len..];
        let n = s.len().min(room.len());
        room[..n].copy_from_slice(&s.as_bytes()[..n]);
        self.len += n;
        Ok(())
    }
}

/// Sends one report at a time and repeats each part until the collector confirms it.
pub struct Sender {
    origin: Origin,
    /// Number of the report in `text`.
    report: u32,
    text: [u8; MAX_REPORT],
    /// Length of the current report, or 0 if there is none.
    len: usize,
    part: u16,
    /// When the current part last went out.
    sent: Option<u64>,
    /// How often it went out without an answer.
    tries: u32,
}

impl Sender {
    pub const fn new(origin: Origin) -> Self {
        Self { origin, report: 0, text: [0; MAX_REPORT], len: 0, part: 0, sent: None, tries: 0 }
    }

    pub fn origin(&self) -> Origin {
        self.origin
    }

    /// Whether the collector has everything so far.
    pub fn is_idle(&self) -> bool {
        self.len == 0
    }

    /// Start the next report. Only an idle sender takes one.
    pub fn start(&mut self, fill: impl FnOnce(&mut Text)) {
        debug_assert!(self.is_idle());
        let mut text = Text::new(&mut self.text);
        fill(&mut text);
        (self.len, self.part, self.sent) = (text.len, 0, None);
    }

    /// Send the current part if it is new, or if `resend_after` ticks passed without an
    /// answer. `send` returns whether the network card took the packet.
    /// Returns how often this part went out so far, if it went out just now.
    pub fn poll(
        &mut self,
        now: u64,
        resend_after: u64,
        send: impl FnOnce(&[u8]) -> bool,
    ) -> Option<u32> {
        let waiting = self.sent.is_some_and(|sent| now.wrapping_sub(sent) < resend_after);
        if self.is_idle() || waiting {
            return None;
        }
        let start = self.part as usize * PART_SIZE;
        let part = Part {
            report: self.report,
            index: self.part,
            count: self.parts(),
            data: &self.text[start..self.len.min(start + PART_SIZE)],
        };
        let mut packet = [0; MAX_PACKET];
        let len = Packet { origin: self.origin, body: Body::Part(part) }.write(&mut packet);
        if !send(&packet[..len]) {
            return None;
        }
        (self.sent, self.tries) = (Some(now), self.tries.saturating_add(1));
        Some(self.tries)
    }

    /// Take a packet from the collector.
    pub fn receive(&mut self, packet: &[u8]) {
        let Some(Packet { origin, body }) = Packet::parse(packet) else { return };
        if origin != self.origin || self.is_idle() || self.sent.is_none() {
            return;
        }
        match body {
            Body::Ack { report, index } if (report, index) == (self.report, self.part) => {
                (self.part, self.sent) = (self.part + 1, None);
            }
            Body::Restart { report } if report == self.report => {
                (self.part, self.sent) = (0, None);
            }
            // An answer to a repeated part may come late, and it must not skip anything.
            _ => return,
        }
        self.tries = 0;
        if self.part == self.parts() {
            self.len = 0;
            self.report += 1;
        }
    }

    fn parts(&self) -> u16 {
        self.len.div_ceil(PART_SIZE) as u16
    }
}

#[cfg(test)]
mod tests {
    extern crate std;

    use core::fmt::Write;
    use std::{vec, vec::Vec};

    use super::*;

    const ORIGIN: Origin = Origin { machine: [2, 0, 0, 0, 0, 7], session: 99 };

    fn bytes(body: Body) -> Vec<u8> {
        let mut to = [0; MAX_PACKET];
        let len = Packet { origin: ORIGIN, body }.write(&mut to);
        to[..len].to_vec()
    }

    #[test]
    fn packets_survive_a_round_trip() {
        let full = [7; PART_SIZE];
        for body in [
            Body::Stats(b"execs=1"),
            Body::Part(Part { report: 3, index: 0, count: 2, data: &full }),
            Body::Part(Part { report: 3, index: 1, count: 2, data: b"end" }),
            Body::Ack { report: u32::MAX, index: 23 },
            Body::Restart { report: 7 },
        ] {
            let mut packet = bytes(body);
            packet.extend([0; 20]); // Ethernet's padding
            assert_eq!(Packet::parse(&packet), Some(Packet { origin: ORIGIN, body }));
        }
    }

    #[test]
    fn rejects_malformed_packets() {
        let good = bytes(Body::Part(Part { report: 0, index: 0, count: 1, data: b"text" }));
        assert!(Packet::parse(&good).is_some());
        for cut in 0..good.len() {
            assert_eq!(Packet::parse(&good[..cut]), None);
        }
        // Magic, kind, index behind the count, too many parts, length.
        for (at, value) in [(0, b'X'), (4, 9), (24, 1), (27, 1), (29, 0xFF)] {
            let mut bad = good.clone();
            bad[at] = value;
            assert_eq!(Packet::parse(&bad), None, "byte {at}");
        }
        let short = bytes(Body::Part(Part { report: 0, index: 0, count: 2, data: b"short" }));
        assert_eq!(Packet::parse(&short), None, "only the last part may be short");
    }

    /// Send `reports` while every packet with a number in `lost` disappears. Returns what
    /// arrived, and how many packets it took.
    fn deliver(reports: &[&str], lost: impl Fn(usize) -> bool) -> (Vec<Vec<u8>>, usize) {
        let mut sender = Sender::new(ORIGIN);
        let (mut todo, mut arrived, mut current) = (reports.iter(), Vec::new(), Vec::new());
        let (mut packets, mut next) = (0, (0, 0));
        for now in 0..100_000u64 {
            if sender.is_idle() {
                let Some(report) = todo.next() else { break };
                sender.start(|text| text.write_str(report).unwrap());
            }
            let mut sent = None;
            sender.poll(now, 10, |packet| {
                sent = Some(packet.to_vec());
                true
            });
            let Some(packet) = sent else { continue };
            packets += 1;
            if lost(packets) {
                continue;
            }
            let Some(Packet { body: Body::Part(part), .. }) = Packet::parse(&packet) else {
                panic!("{packet:?}");
            };
            if (part.report, part.index) == next {
                current.extend_from_slice(part.data);
                next = (part.report, part.index + 1);
                if next.1 == part.count {
                    arrived.push(core::mem::take(&mut current));
                    next = (part.report + 1, 0);
                }
            }
            packets += 1;
            if !lost(packets) {
                sender.receive(&bytes(Body::Ack { report: part.report, index: part.index }));
            }
        }
        (arrived, packets)
    }

    #[test]
    fn every_report_arrives_despite_lost_packets() {
        let long = "x".repeat(3 * PART_SIZE);
        let reports = ["one", &long, "three"];
        let expected: Vec<_> = reports.iter().map(|r| r.as_bytes().to_vec()).collect();
        assert_eq!(deliver(&reports, |_| false), (expected.clone(), 10));
        let (arrived, packets) = deliver(&reports, |n| n % 3 == 0 || (5..45).contains(&n));
        assert_eq!(arrived, expected);
        assert!(packets > 45);
        assert_eq!(deliver(&reports, |_| true).0, vec![Vec::<u8>::new(); 0]);
    }

    #[test]
    fn a_restarted_collector_gets_the_whole_report() {
        let mut sender = Sender::new(ORIGIN);
        sender.start(|text| text.write_str(&"x".repeat(2 * PART_SIZE)).unwrap());
        let mut indexes = Vec::new();
        for (now, answer) in [
            Body::Ack { report: 0, index: 0 },
            Body::Restart { report: 9 }, // concerns another report
            Body::Restart { report: 0 },
            Body::Ack { report: 0, index: 0 },
            Body::Ack { report: 0, index: 1 },
        ]
        .into_iter()
        .enumerate()
        {
            sender.poll(now as u64, 1, |packet| {
                let Some(Packet { body: Body::Part(part), .. }) = Packet::parse(packet) else {
                    panic!("{packet:?}");
                };
                indexes.push(part.index);
                true
            });
            sender.receive(&bytes(answer));
        }
        assert_eq!(indexes, [0, 1, 1, 0, 1]);
        assert!(sender.is_idle());
    }

    #[test]
    fn strays_and_a_busy_card_change_nothing() {
        let mut sender = Sender::new(ORIGIN);
        sender.receive(&bytes(Body::Ack { report: 0, index: 0 }));
        assert!(sender.is_idle());
        sender.start(|text| text.write_str("report").unwrap());
        sender.receive(&bytes(Body::Ack { report: 0, index: 0 })); // not sent yet
        let mut tries = 0;
        for now in 0..3 {
            sender.poll(now, 10, |_| {
                tries += 1;
                false
            });
        }
        assert_eq!(tries, 3, "a packet that the card refused goes out as soon as possible");
        sender.poll(3, 10, |_| true);
        let other = Packet {
            origin: Origin { session: 1, ..ORIGIN },
            body: Body::Ack { report: 0, index: 0 },
        };
        let mut packet = [0; MAX_PACKET];
        let len = other.write(&mut packet);
        sender.receive(&packet[..len]);
        sender.receive(&bytes(Body::Ack { report: 0, index: 1 }));
        sender.receive(b"noise");
        assert!(!sender.is_idle());
        sender.receive(&bytes(Body::Ack { report: 0, index: 0 }));
        assert!(sender.is_idle());
    }

    #[test]
    fn text_stops_at_its_capacity() {
        let mut room = [0; 4];
        let mut text = Text::new(&mut room);
        write!(text, "ab{}", 345).unwrap();
        text.write_str("more").unwrap();
        assert_eq!(text.as_bytes(), b"ab34");
    }
}
