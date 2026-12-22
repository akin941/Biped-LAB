//! Status packet, robot to host (ADR-0016): what the runtime knows, once per
//! control period, for a planner outside the process.
//!
//! ```text
//! "BPST" | ver u16 | session u64 | seq u64 | step u64 | time f64 (s)
//! | quat w x y z 4 f64 | gyro x y z 3 f64 (rad/s, body)
//! | gated vx vy wz 3 f64 | bus_voltage f64 (V) | max_temperature f64 (deg C)
//! | bits u32 | torque_enable u8 | n u8 | n x range f64 (m) | tag[16]
//! ```
//! Little-endian, 156 + 8 n bytes. Key, session, version and tag are those of
//! the command channel (`channel.rs`), which also sends it; the magic keeps the
//! packet types apart. Authenticated, not encrypted.

use crate::auth::ct_eq;
use crate::channel::{tag, u64_at, TAG, VERSION};
use crate::gate::Command;

pub const STATUS: &[u8; 4] = b"BPST";
/// Bytes before the ranges.
const HEAD: usize = 140;

pub fn status_size(n_ranges: usize) -> usize {
    HEAD + 8 * n_ranges + TAG
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Status {
    pub step: u64,
    pub time: f64,
    pub quat: [f64; 4],
    pub gyro: [f64; 3],
    /// The gate's output this period.
    pub cmd: Command,
    pub bus_voltage: f64,
    /// NaN when the servos do not report one (PWM build).
    pub max_temperature: f64,
    /// The action's fault and event bits.
    pub bits: u32,
    pub torque_enable: bool,
    /// As in `protocol::StateFrame`: metres, NaN = no fresh reading.
    pub ranges: Vec<f64>,
}

pub fn encode(key: &[u8], session: u64, seq: u64, s: &Status) -> Vec<u8> {
    let mut b = Vec::with_capacity(status_size(s.ranges.len()));
    b.extend_from_slice(STATUS);
    b.extend_from_slice(&VERSION.to_le_bytes());
    for v in [session, seq, s.step] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    for v in std::iter::once(&s.time)
        .chain(&s.quat)
        .chain(&s.gyro)
        .chain(&[s.cmd.vx, s.cmd.vy, s.cmd.wz])
        .chain(&[s.bus_voltage, s.max_temperature])
    {
        b.extend_from_slice(&v.to_le_bytes());
    }
    b.extend_from_slice(&s.bits.to_le_bytes());
    b.push(u8::from(s.torque_enable));
    // At most protocol::MAX_RANGES or vl53l0x::MAX_SENSORS values.
    b.push(s.ranges.len() as u8);
    for v in &s.ranges {
        b.extend_from_slice(&v.to_le_bytes());
    }
    let t = tag(key, &b);
    b.extend_from_slice(&t);
    b
}

/// (session, seq, status) of a packet with a valid tag; the host side, here
/// for tests.
pub fn decode(key: &[u8], b: &[u8]) -> Option<(u64, u64, Status)> {
    if b.len() < status_size(0) || &b[0..4] != STATUS || b[4..6] != VERSION.to_le_bytes() {
        return None;
    }
    let n = b[HEAD - 1] as usize;
    let end = b.len() - TAG;
    if b.len() != status_size(n) || !ct_eq(&tag(key, &b[..end]), &b[end..]) {
        return None;
    }
    let f = |k: usize| f64::from_bits(u64_at(b, 30 + 8 * k));
    let status = Status {
        step: u64_at(b, 22),
        time: f(0),
        quat: [f(1), f(2), f(3), f(4)],
        gyro: [f(5), f(6), f(7)],
        cmd: Command {
            vx: f(8),
            vy: f(9),
            wz: f(10),
        },
        bus_voltage: f(11),
        max_temperature: f(12),
        bits: u32::from_le_bytes(b[134..138].try_into().expect("4 bytes")),
        torque_enable: b[138] != 0,
        ranges: (0..n).map(|k| f64::from_bits(u64_at(b, HEAD + 8 * k))).collect(),
    };
    Some((u64_at(b, 6), u64_at(b, 14), status))
}

#[cfg(test)]
mod tests {
    use super::*;

    const KEY: &[u8] = b"0123456789abcdef0123456789abcdef";

    fn status() -> Status {
        Status {
            step: 3,
            time: 0.5,
            quat: [1.0, 0.1, 0.2, 0.3],
            gyro: [0.4, 0.5, 0.6],
            cmd: Command {
                vx: 0.25,
                vy: -0.1,
                wz: 0.75,
            },
            bus_voltage: 7.4,
            max_temperature: 35.0,
            bits: 0x0000_0410,
            torque_enable: true,
            ranges: vec![0.4, 1.2, 0.7],
        }
    }

    #[test]
    fn golden_layout() {
        let b = encode(KEY, 0x1122, 9, &status());
        assert_eq!((b.len(), status_size(0)), (156 + 8 * 3, 156));
        assert_eq!(&b[0..6], b"BPST\x02\x00");
        assert_eq!((u64_at(&b, 6), u64_at(&b, 14), u64_at(&b, 22)), (0x1122, 9, 3));
        // time, quat, gyro, gated command, voltage, temperature from byte 30.
        let f64s: [f64; 13] = [0.5, 1.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.25, -0.1, 0.75, 7.4, 35.0];
        for (k, v) in f64s.iter().enumerate() {
            assert_eq!(b[30 + 8 * k..38 + 8 * k], v.to_le_bytes(), "value {k}");
        }
        assert_eq!(b[134..140], [0x10, 0x04, 0, 0, 1, 3]);
        for (k, v) in [0.4f64, 1.2, 0.7].iter().enumerate() {
            assert_eq!(b[140 + 8 * k..148 + 8 * k], v.to_le_bytes(), "range {k}");
        }
        assert_eq!(b[164..], crate::auth::hmac_sha256(KEY, &b[..164])[..16]);
    }

    #[test]
    fn decode_checks_tag_key_type_and_length() {
        let b = encode(KEY, 1, 2, &status());
        assert_eq!(decode(KEY, &b), Some((1, 2, status())));
        assert_eq!(decode(b"wrong-key-wrong-key!", &b), None);
        assert_eq!(decode(KEY, &b[..b.len() - 1]), None);
        for at in [0, 4, 30, 138, 139, 150, 170] {
            let mut t = b.clone();
            t[at] ^= 1;
            assert_eq!(decode(KEY, &t), None, "byte {at}");
        }
        // A missing reading stays NaN.
        let mut s = status();
        s.ranges = vec![f64::NAN];
        assert!(decode(KEY, &encode(KEY, 1, 2, &s)).unwrap().2.ranges[0].is_nan());
    }
}
