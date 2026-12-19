//! Patricia's perspective evaluation core (Version B seed).
//!
//! Patricia (Adam Kulju, MIT) uses three tiny fully-connected networks, one per
//! game phase.  Each network is
//!
//! ```text
//! 768 piece-square inputs per perspective
//!   -> 1024 accumulator lanes              (int16, shared feature table)
//!   -> SCReLU(clamp(acc, 0, 255)^2)        (per perspective)
//!   -> 2 x 1024 -> 1                       (int16 output weights)
//! ```
//!
//! The 768 features are six piece types x two colours x 64 squares.  There is
//! no king bucket and no threat input: unlike Stockfish's HalfKAv2_hm this net
//! is a pure perspective evaluator.  That makes it a deliberately different
//! starting point for the bootstrap pipeline in Version B.
//!
//! File layout (little endian, no header):
//!   768*1024 i16 feature weights, 1024 i16 feature bias,
//!   2048 i16 output weights, 1 i16 output bias.
//!
//! The arithmetic below is the exact integer forward pass from Patricia's
//! `NNUE_State::evaluate`; the three reference values in the unit test were
//! produced by a locally built Patricia 5 binary.

use crate::bitboard::pop_lsb;
use crate::nnue::{Accumulator, FT_HALF};
use crate::position::Position;
use crate::types::*;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

pub const INPUTS: usize = 768;
pub const HIDDEN: usize = FT_HALF; // Patricia uses 1024 as well
pub const NETS: usize = 3;
const FEATURE_SLOTS: usize = 384; // 6 piece types * 64 squares per colour
const PHASE_BOUND: i32 = 3500;
const QA: i64 = 255;
const QB: i64 = 64;
const SCALE: i64 = 400;

const NET_BYTES: usize = INPUTS * HIDDEN * 2 + HIDDEN * 2 + HIDDEN * 2 * 2 + 2;

const _: () = assert!(HIDDEN == 1024);

#[derive(Clone)]
pub struct PatriciaNet {
    /// 768 x 1024, feature-major.
    ft: Vec<i16>,
    /// 1024.
    bias: Vec<i16>,
    /// 2048: first half for White's accumulator, second half for Black's.
    out: Vec<i16>,
    out_bias: i16,
}

#[derive(Clone)]
pub struct PatriciaNets {
    nets: [PatriciaNet; NETS],
    /// Accumulator units per 1.0 of activation.  Patricia's seed nets use 255;
    /// trained nets can use a finer grid (stored in `scale.txt` in the net
    /// directory) to reduce int16 quantisation noise.  The output weights and
    /// file size are unchanged.
    ft_scale: i32,
}

impl PatriciaNet {
    fn from_bytes(bytes: &[u8]) -> Result<PatriciaNet, String> {
        if bytes.len() != NET_BYTES {
            return Err(format!(
                "patricia: net has {} bytes, expected {}",
                bytes.len(),
                NET_BYTES
            ));
        }
        let mut off = 0;
        let mut take_i16 = |count: usize| {
            let mut v = Vec::with_capacity(count);
            for i in 0..count {
                let p = off + i * 2;
                v.push(i16::from_le_bytes([bytes[p], bytes[p + 1]]));
            }
            off += count * 2;
            v
        };
        let ft = take_i16(INPUTS * HIDDEN);
        let bias = take_i16(HIDDEN);
        let out = take_i16(HIDDEN * 2);
        let out_bias = i16::from_le_bytes([bytes[off], bytes[off + 1]]);
        off += 2;
        debug_assert_eq!(off, NET_BYTES);
        Ok(PatriciaNet {
            ft,
            bias,
            out,
            out_bias,
        })
    }

    #[inline]
    fn feature(pc: u8, sq: u8, persp: usize) -> usize {
        let color = piece_color(pc).idx();
        let pt = piece_type(pc);
        if persp == 0 {
            // White perspective: own pieces use 0..383, enemy 384..767.
            color * FEATURE_SLOTS + pt * 64 + sq as usize
        } else {
            // Black perspective: colours are swapped and the board is flipped.
            (color ^ 1) * FEATURE_SLOTS + pt * 64 + (sq ^ 56) as usize
        }
    }

    #[inline]
    fn add_row(acc: &mut [i16; HIDDEN], ft: &[i16], idx: usize, add: bool) {
        let row = &ft[idx * HIDDEN..(idx + 1) * HIDDEN];
        if add {
            for (a, w) in acc.iter_mut().zip(row) {
                *a = a.wrapping_add(*w);
            }
        } else {
            for (a, w) in acc.iter_mut().zip(row) {
                *a = a.wrapping_sub(*w);
            }
        }
    }

    #[inline]
    fn apply(&self, acc: &mut [[i16; HIDDEN]; 2], pc: u8, sq: u8, add: bool) {
        let iw = Self::feature(pc, sq, 0);
        let ib = Self::feature(pc, sq, 1);
        Self::add_row(&mut acc[0], &self.ft, iw, add);
        Self::add_row(&mut acc[1], &self.ft, ib, add);
    }

    fn refresh(&self, pos: &Position, acc: &mut [[i16; HIDDEN]; 2]) {
        acc[0].copy_from_slice(&self.bias);
        acc[1].copy_from_slice(&self.bias);
        for pc in 0..12u8 {
            let mut b = pos.bb[pc as usize];
            while b != 0 {
                let sq = pop_lsb(&mut b);
                self.apply(acc, pc, sq, true);
            }
        }
    }

    fn value(&self, acc: &[[i16; HIDDEN]; 2], stm: usize, qa: i32) -> i32 {
        // Patricia stores output weights for (White accumulator, Black
        // accumulator).  The score is from the side to move's point of view,
        // so swap the halves when Black is to move.
        let (w_white, w_black) = if stm == WHITE {
            (&self.out[..HIDDEN], &self.out[HIDDEN..])
        } else {
            (&self.out[HIDDEN..], &self.out[..HIDDEN])
        };

        let qa16 = qa as i16;
        let mut raw: i64 = 0;
        for i in 0..HIDDEN {
            let a = acc[0][i].clamp(0, qa16) as i64;
            let b = acc[1][i].clamp(0, qa16) as i64;
            raw += a * a * w_white[i] as i64;
            raw += b * b * w_black[i] as i64;
        }
        let biased = raw + self.out_bias as i64 * qa as i64;
        (biased * SCALE / (qa as i64 * qa as i64 * QB)) as i32
    }
}

impl PatriciaNets {
    pub fn from_bytes(a: &[u8], b: &[u8], c: &[u8]) -> Result<PatriciaNets, String> {
        Ok(PatriciaNets {
            nets: [
                PatriciaNet::from_bytes(a)?,
                PatriciaNet::from_bytes(b)?,
                PatriciaNet::from_bytes(c)?,
            ],
            ft_scale: 1,
        })
    }

    fn with_scale(mut self, ft_scale: i32) -> PatriciaNets {
        if ft_scale > 0 {
            self.ft_scale = ft_scale;
        }
        self
    }

    /// Read the optional accumulator scale from a net directory.  Seed nets
    /// have no file and use Patricia's original 255-unit grid.
    pub fn read_scale(dir: &str) -> i32 {
        std::fs::read_to_string(format!("{dir}/scale.txt"))
            .ok()
            .and_then(|s| s.trim().parse::<i32>().ok())
            .filter(|&s| s > 0 && s <= 128)
            .unwrap_or(1)
    }

    /// Load `fingolfin.nnue`, `finarfin.nnue` and `feanor.nnue` from a
    /// directory.  The order matters: middlegame, endgame, sacrifice.
    pub fn load_dir(dir: &str) -> Result<PatriciaNets, String> {
        let read = |name: &str| {
            let path = format!("{dir}/{name}");
            std::fs::read(&path).map_err(|e| format!("patricia: read {path}: {e}"))
        };
        let scale = Self::read_scale(dir);
        Ok(Self::from_bytes(
            &read("fingolfin.nnue")?,
            &read("finarfin.nnue")?,
            &read("feanor.nnue")?,
        )?
        .with_scale(scale))
    }

    #[cfg(feature = "embed-patricia")]
    pub fn embedded() -> Result<PatriciaNets, String> {
        Self::from_bytes(
            include_bytes!("../tools/nets/patricia/fingolfin.nnue"),
            include_bytes!("../tools/nets/patricia/finarfin.nnue"),
            include_bytes!("../tools/nets/patricia/feanor.nnue"),
        )
    }

    #[inline]
    pub fn phase(pos: &Position) -> usize {
        let vals = [100, 300, 300, 500, 900, 0];
        let mut m = 0;
        for pc in 0..12usize {
            m += pos.bb[pc].count_ones() as i32 * vals[piece_type(pc as u8)];
        }
        if m < PHASE_BOUND {
            1
        } else {
            0
        }
    }

    fn valid(acc: &Accumulator, gen: u64, phase: usize) -> bool {
        acc.computed && acc.generation == gen && acc.tag == 1 && acc.net_idx == phase as u8
    }

    fn ensure(&self, pos: &mut Position, phase: usize, gen: u64) {
        let ply = pos.history.len();
        while pos.nnue_stack.len() <= ply {
            pos.nnue_stack.push(Accumulator::new());
            pos.nnue_dirty.push(crate::nnue::Dirty::empty());
        }
        if Self::valid(&pos.nnue_stack[ply], gen, phase) {
            return;
        }

        let mut base = None;
        for j in (0..ply).rev() {
            if Self::valid(&pos.nnue_stack[j], gen, phase) {
                base = Some(j);
                break;
            }
        }

        if let Some(b) = base {
            let (head, tail) = pos.nnue_stack.split_at_mut(ply);
            tail[0].acc = head[b].acc;
            // Apply every move delta between the ancestor and this ply.
            for k in b + 1..=ply {
                let d = pos.nnue_dirty[k];
                for &(pc, sq, add) in &d.changes[..d.n as usize] {
                    let iw = PatriciaNet::feature(pc, sq, 0);
                    let ib = PatriciaNet::feature(pc, sq, 1);
                    let net = &self.nets[phase];
                    PatriciaNet::add_row((&mut tail[0].acc[0][..HIDDEN]).try_into().unwrap(), &net.ft, iw, add);
                    PatriciaNet::add_row((&mut tail[0].acc[1][..HIDDEN]).try_into().unwrap(), &net.ft, ib, add);
                }
            }
        } else {
            let net = &self.nets[phase];
            let mut acc = [[0i16; HIDDEN]; 2];
            net.refresh(pos, &mut acc);
            pos.nnue_stack[ply].acc[0][..HIDDEN].copy_from_slice(&acc[0]);
            pos.nnue_stack[ply].acc[1][..HIDDEN].copy_from_slice(&acc[1]);
        }

        let e = &mut pos.nnue_stack[ply];
        e.computed = true;
        e.generation = gen;
        e.tag = 1;
        e.net_idx = phase as u8;
    }

    pub fn evaluate(&self, pos: &mut Position) -> i32 {
        let phase = Self::phase(pos);
        let gen = GENERATION.load(Ordering::Relaxed);
        self.ensure(pos, phase, gen);
        let ply = pos.history.len();
        let a0: &[i16; HIDDEN] = (&pos.nnue_stack[ply].acc[0][..HIDDEN]).try_into().unwrap();
        let a1: &[i16; HIDDEN] = (&pos.nnue_stack[ply].acc[1][..HIDDEN]).try_into().unwrap();
        self.nets[phase].value(&[*a0, *a1], pos.stm.idx(), QA as i32 * self.ft_scale)
    }
}

static ACTIVE: RwLock<Option<Arc<PatriciaNets>>> = RwLock::new(None);
static ENABLED: AtomicBool = AtomicBool::new(false);
/// Separate from the Stockfish-15 generation so the two backends never reuse
/// each other's accumulators.
static GENERATION: AtomicU64 = AtomicU64::new(1);

fn install(nets: PatriciaNets) -> Result<(), String> {
    *ACTIVE.write().unwrap() = Some(Arc::new(nets));
    ENABLED.store(true, Ordering::Relaxed);
    GENERATION.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

pub fn load_dir(dir: &str) -> Result<(), String> {
    install(PatriciaNets::load_dir(dir)?)
}

#[cfg(feature = "embed-patricia")]
pub fn load_embedded() -> Result<(), String> {
    install(PatriciaNets::embedded()?)
}

pub fn unload() {
    ENABLED.store(false, Ordering::Relaxed);
    *ACTIVE.write().unwrap() = None;
    GENERATION.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub fn is_enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

pub fn snapshot() -> Option<Arc<PatriciaNets>> {
    if !is_enabled() {
        return None;
    }
    ACTIVE.read().unwrap().as_ref().map(Arc::clone)
}

#[inline]
pub fn try_evaluate_with(pos: &mut Position, nets: &PatriciaNets) -> i32 {
    nets.evaluate(pos)
}

pub fn try_evaluate(pos: &mut Position) -> Option<i32> {
    let nets = snapshot()?;
    Some(try_evaluate_with(pos, &nets))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load() -> Option<PatriciaNets> {
        PatriciaNets::load_dir("tools/nets/patricia").ok()
    }

    /// Reference values from a locally built Patricia 5 binary (`eval`
    /// command, phase chosen by material only).
    #[test]
    fn matches_patricia_reference() {
        let Some(nets) = load() else { return; };
        let cases = [
            ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 112),
            (
                "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
                -197,
            ),
            ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 99),
        ];
        for (fen, want) in cases {
            let mut pos = Position::from_fen(fen);
            assert_eq!(nets.evaluate(&mut pos), want, "static eval for {fen}");
        }
    }

    #[test]
    fn ft_scale_multiplies_acc_units_exactly() {
        let Ok(a) = std::fs::read("tools/nets/patricia/fingolfin.nnue") else { return; };
        let Ok(b) = std::fs::read("tools/nets/patricia/finarfin.nnue") else { return; };
        let Ok(c) = std::fs::read("tools/nets/patricia/feanor.nnue") else { return; };
        let base = PatriciaNets::from_bytes(&a, &b, &c).unwrap();
        let mut scaled = base.clone().with_scale(4);
        for net in &mut scaled.nets {
            for w in net.ft.iter_mut() {
                *w = w.wrapping_mul(4);
            }
            for w in net.bias.iter_mut() {
                *w = w.wrapping_mul(4);
            }
            // The bias term is added as out_bias * QH, so it scales with S,
            // while the feature term scales with S^2.
            net.out_bias = net.out_bias.wrapping_mul(4);
        }
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        ];
        for fen in fens {
            let mut p1 = Position::from_fen(fen);
            let mut p2 = Position::from_fen(fen);
            assert_eq!(base.evaluate(&mut p1), scaled.evaluate(&mut p2), "{fen}");
        }
    }

    #[test]
    fn incremental_matches_refresh() {
        let Some(nets) = load() else { return; };
        install(nets.clone()).unwrap();
        let mut pos = Position::startpos();
        let _ = try_evaluate_with(&mut pos, &nets);

        let ucis = [
            "e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5c6", "d7c6",
            "e1g1", "f8e7", "d2d4", "e5d4", "f3d4", "g8f6",
        ];
        for uci in ucis {
            let m = pos.parse_uci_move(uci).unwrap_or_else(|| panic!("illegal {uci}"));
            pos.make_move(m);
            let incremental = try_evaluate_with(&mut pos, &nets);
            let fresh = nets.evaluate(&mut Position::from_fen(&pos.fen()));
            assert_eq!(incremental, fresh, "incremental mismatch after {uci}");
        }
        unload();
    }
}
