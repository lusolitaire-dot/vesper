mod lc0_map;

use flate2::read::GzDecoder;
use lc0_map::LC0_IDX_TO_MOVE;
use std::env;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::Path;
use std::time::Instant;
use tar::Archive;
use tempest::bitboard::tables;
use tempest::mcts_policy_v2::MctsPolicyV2;
use tempest::movegen::MoveList;
use tempest::position::Position as VPos;
use tempest::types::*;

const POL_PAD_FEAT: u16 = 768;
const POL_MAX_MOVES: usize = 96;
const V2_MAX_MOVES: usize = 64;
const V6_REC_BYTES: usize = 8356;

#[repr(C)]
struct SoftPShardRecord {
    feats: [u16; 32],
    from_slots: [u16; POL_MAX_MOVES],
    to_slots: [u16; POL_MAX_MOVES],
    probs_u16: [u16; POL_MAX_MOVES],
    n_feats: u8,
    n_moves: u8,
    flags: u8,
    pad: u8,
    root_q: f32,
}

impl SoftPShardRecord {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        unsafe {
            std::slice::from_raw_parts(
                (self as *const SoftPShardRecord) as *const u8,
                std::mem::size_of::<SoftPShardRecord>(),
            )
        }
    }
}

#[repr(C)]
struct PolV2Record {
    feats: [u16; 32],         // 64B (768 = pad)
    move_idx: [u16; V2_MAX_MOVES],  // 128B (0..1857)
    probs_u16: [u16; V2_MAX_MOVES], // 128B
    n_feats: u8,              // 1B
    n_moves: u8,              // 1B
    pad: u16,                 // 2B
    root_q: f32,              // 4B
}

impl PolV2Record {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        unsafe {
            std::slice::from_raw_parts(
                (self as *const PolV2Record) as *const u8,
                std::mem::size_of::<PolV2Record>(),
            )
        }
    }
}

#[inline]
fn piece_subnet_idx(pt: usize, good_see: bool) -> usize {
    if pt == KING {
        10
    } else {
        pt * 2 + usize::from(good_see)
    }
}

#[inline]
fn rev_files_u64(x: u64) -> u64 {
    let mut b = x.to_le_bytes();
    for v in b.iter_mut() {
        *v = v.reverse_bits();
    }
    u64::from_le_bytes(b)
}

#[inline]
fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
}

#[inline]
fn read_f32_le(buf: &[u8], off: usize) -> f32 {
    f32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
}

fn decode_v6_to_fen(rec: &[u8]) -> Option<String> {
    let ver = u32::from_le_bytes(rec[0..4].try_into().unwrap());
    let ifmt = u32::from_le_bytes(rec[4..8].try_into().unwrap());
    if ver != 6 || ifmt != 1 {
        return None;
    }
    let mut board = [b'.'; 64];
    let chars_w = [b'P', b'N', b'B', b'R', b'Q', b'K'];
    let chars_b = [b'p', b'n', b'b', b'r', b'q', b'k'];
    let mut wk = false;
    let mut bk = false;
    for i in 0..6 {
        let mut pw = rev_files_u64(read_u64_le(rec, 7440 + i * 8));
        while pw != 0 {
            let sq = pw.trailing_zeros() as usize;
            pw &= pw - 1;
            board[sq] = chars_w[i];
            if i == 5 {
                wk = true;
            }
        }
        let mut pb = rev_files_u64(read_u64_le(rec, 7440 + (i + 6) * 8));
        while pb != 0 {
            let sq = pb.trailing_zeros() as usize;
            pb &= pb - 1;
            board[sq] = chars_b[i];
            if i == 5 {
                bk = true;
            }
        }
    }
    if !wk || !bk {
        return None;
    }
    let mut s = String::with_capacity(80);
    for r in (0..8).rev() {
        let mut empty = 0u8;
        for f in 0..8 {
            let c = board[r * 8 + f];
            if c == b'.' {
                empty += 1;
            } else {
                if empty > 0 {
                    s.push((b'0' + empty) as char);
                    empty = 0;
                }
                s.push(c as char);
            }
        }
        if empty > 0 {
            s.push((b'0' + empty) as char);
        }
        if r > 0 {
            s.push('/');
        }
    }
    s.push_str(" w ");
    let mut castle = String::with_capacity(4);
    if rec[8273] != 0 {
        castle.push('K');
    }
    if rec[8272] != 0 {
        castle.push('Q');
    }
    if rec[8275] != 0 {
        castle.push('k');
    }
    if rec[8274] != 0 {
        castle.push('q');
    }
    if castle.is_empty() {
        s.push('-');
    } else {
        s.push_str(&castle);
    }
    s.push_str(" - ");
    let rule50 = rec[8277].min(100);
    s.push_str(&rule50.to_string());
    s.push_str(" 1");
    Some(s)
}

fn encode_v6_v2(rec: &[u8]) -> Option<PolV2Record> {
    let ver = u32::from_le_bytes(rec[0..4].try_into().unwrap());
    let ifmt = u32::from_le_bytes(rec[4..8].try_into().unwrap());
    if ver != 6 || ifmt != 1 {
        return None;
    }
    let root_q = read_f32_le(rec, 8280);

    // Direct plane -> 768 STM-perspective features (NO horizontal flip -> 1:1 with Lc0 1858 indices!)
    let mut out = PolV2Record {
        feats: [POL_PAD_FEAT; 32],
        move_idx: [0; V2_MAX_MOVES],
        probs_u16: [0; V2_MAX_MOVES],
        n_feats: 0,
        n_moves: 0,
        pad: 0,
        root_q,
    };
    let mut nf = 0usize;
    let mut wk = false;
    let mut bk = false;
    for i in 0..6 {
        let mut pw = rev_files_u64(read_u64_le(rec, 7440 + i * 8));
        while pw != 0 {
            let sq = pw.trailing_zeros() as usize;
            pw &= pw - 1;
            if i == 5 {
                wk = true;
            }
            if nf < 32 {
                out.feats[nf] = (i * 64 + sq) as u16;
                nf += 1;
            }
        }
        let mut pb = rev_files_u64(read_u64_le(rec, 7440 + (i + 6) * 8));
        while pb != 0 {
            let sq = pb.trailing_zeros() as usize;
            pb &= pb - 1;
            if i == 5 {
                bk = true;
            }
            if nf < 32 {
                out.feats[nf] = (384 + i * 64 + sq) as u16;
                nf += 1;
            }
        }
    }
    if !wk || !bk {
        return None;
    }
    out.n_feats = nf as u8;

    let mut nm = 0usize;
    let mut p_sum = 0.0f32;
    let mut raw_p = [0.0f32; V2_MAX_MOVES];
    for idx in 0..1858 {
        let p = read_f32_le(rec, 8 + idx * 4);
        if p < 0.0 || !p.is_finite() {
            continue;
        }
        if nm >= V2_MAX_MOVES {
            return None;
        }
        out.move_idx[nm] = idx as u16;
        raw_p[nm] = p;
        p_sum += p;
        nm += 1;
    }
    if nm == 0 || p_sum < 0.50 {
        return None;
    }
    let inv = 65535.0f32 / p_sum;
    for i in 0..nm {
        out.probs_u16[i] = (raw_p[i] * inv).round().clamp(0.0, 65535.0) as u16;
    }
    out.n_moves = nm as u8;
    // Keep clippy/compiler quiet about unused helper
    let _ = MctsPolicyV2::move_to_idx;
    Some(out)
}

fn encode_v6_soft(rec: &[u8]) -> Option<(SoftPShardRecord, bool, usize, usize)> {
    let fen = decode_v6_to_fen(rec)?;
    let pos = VPos::from_fen(&fen);
    let stm = pos.stm;
    let ksq = pos.king_sq[stm.idx()];
    let flip: u8 = if (ksq & 7) <= 3 { 0x07 } else { 0 };
    let root_q = read_f32_le(rec, 8280);

    let mut lc0_probs: [f32; POL_MAX_MOVES] = [0.0; POL_MAX_MOVES];
    let mut lc0_keys: [(u8, u8, u8); POL_MAX_MOVES] = [(255, 255, 0); POL_MAX_MOVES];
    let mut lc0_n = 0usize;
    let mut prob_sum = 0.0f32;
    let wksq = pos.king_sq[Color::White.idx()];

    for idx in 0..1858 {
        let p = read_f32_le(rec, 8 + idx * 4);
        if p < 0.0 || !p.is_finite() {
            continue;
        }
        let (fs, mut ts, pr) = LC0_IDX_TO_MOVE[idx];
        if fs == 255 {
            continue;
        }
        if fs == wksq && pr == 0 {
            if ts == 7 && (fs as i32 - ts as i32).abs() > 1 {
                ts = 6;
            } else if ts == 0 && (fs as i32 - ts as i32).abs() > 1 {
                ts = 2;
            }
        }
        if lc0_n < POL_MAX_MOVES {
            lc0_keys[lc0_n] = (fs, ts, pr);
            lc0_probs[lc0_n] = p;
            lc0_n += 1;
            prob_sum += p;
        }
    }
    if lc0_n == 0 || prob_sum < 0.50 {
        return None;
    }

    let mut out = SoftPShardRecord {
        feats: [POL_PAD_FEAT; 32],
        from_slots: [0; POL_MAX_MOVES],
        to_slots: [0; POL_MAX_MOVES],
        probs_u16: [0; POL_MAX_MOVES],
        n_feats: 0,
        n_moves: 0,
        flags: 0,
        pad: 0,
        root_q,
    };

    let mut nf = 0usize;
    let mut occ = pos.occ[2];
    while occ != 0 {
        let sq = occ.trailing_zeros() as u8;
        occ &= occ - 1;
        let pc = pos.board[sq as usize];
        let pt = piece_type(pc);
        let is_opp = usize::from(piece_color(pc) != stm);
        if nf < 32 {
            out.feats[nf] = (is_opp * 384 + pt * 64 + (sq ^ flip) as usize) as u16;
            nf += 1;
        }
    }
    out.n_feats = nf as u8;

    let non_pawn_king = (pos.bb[KNIGHT]
        | pos.bb[BISHOP]
        | pos.bb[ROOK]
        | pos.bb[QUEEN]
        | pos.bb[6 + KNIGHT]
        | pos.bb[6 + BISHOP]
        | pos.bb[6 + ROOK]
        | pos.bb[6 + QUEEN])
        .count_ones();
    let is_eg = non_pawn_king <= 6;
    if is_eg {
        out.flags = 1;
    }

    let us_occ = pos.occ[stm.idx()];
    let pinned = pos.blockers_for_king(stm) & us_occ;
    let in_check = pos.in_check(stm);
    let mut ml = MoveList::new();
    if in_check {
        pos.generate_evasions(&mut ml);
    } else {
        pos.generate_pseudo(&mut ml);
    }

    let opp = stm.flip();
    let opp_base = opp.idx() * 6;
    let opp_pawns = pos.bb[opp_base + PAWN];
    let opp_knights = pos.bb[opp_base + KNIGHT];
    let opp_bq = pos.bb[opp_base + BISHOP] | pos.bb[opp_base + QUEEN];
    let opp_rq = pos.bb[opp_base + ROOK] | pos.bb[opp_base + QUEEN];
    let t = tables();
    let full_occ = pos.occ[2];
    let mut opp_att = ((opp_pawns & !tempest::bitboard::FILE_A) >> 9)
        | ((opp_pawns & !tempest::bitboard::FILE_H) >> 7)
        | t.king[pos.king_sq[opp.idx()] as usize];
    let mut bb_n = opp_knights;
    while bb_n != 0 {
        let sq = bb_n.trailing_zeros() as usize;
        bb_n &= bb_n - 1;
        opp_att |= t.knight[sq];
    }
    let mut bb_b = opp_bq;
    while bb_b != 0 {
        let sq = bb_b.trailing_zeros() as u8;
        bb_b &= bb_b - 1;
        opp_att |= pos.magics.bishop_attacks(sq, full_occ);
    }
    let mut bb_r = opp_rq;
    while bb_r != 0 {
        let sq = bb_r.trailing_zeros() as u8;
        bb_r &= bb_r - 1;
        opp_att |= pos.magics.rook_attacks(sq, full_occ);
    }

    let mut nm = 0usize;
    let mut matched = 0usize;
    let mut matched_prob = 0.0f32;
    let mut raw_p = [0.0f32; POL_MAX_MOVES];

    for i in 0..ml.len {
        let m = ml.get(i);
        if !pos.is_legal_fast(m, pinned, in_check) {
            continue;
        }
        if nm >= POL_MAX_MOVES {
            return None;
        }
        let from_sq = m.from();
        let to_sq = m.to();
        let pt = piece_type(pos.board[from_sq as usize]);
        let flip_from = (from_sq ^ flip) as usize;
        let flip_to = (to_sq ^ flip) as usize;

        let adj_to = if m.is_castle() {
            let file = if (flip_to & 7) < (flip_from & 7) { 1 } else { 0 };
            (flip_to & !7) | file
        } else if m.is_promo() {
            match m.promo_pt() {
                KNIGHT => flip_to & 7,
                BISHOP | ROOK => 8 | (flip_to & 7),
                _ => flip_to,
            }
        } else {
            flip_to
        };

        let good_see = if pt == KING {
            false
        } else if !m.is_ep() && !m.is_promo() && pos.board[to_sq as usize] == EMPTY {
            let to_bb = 1u64 << to_sq;
            let from_bb = 1u64 << from_sq;
            let ti = to_sq as usize;
            if (opp_att & to_bb) == 0
                && ((t.bishop_rays[ti] & from_bb) == 0 || (t.bishop_rays[ti] & opp_bq) == 0)
                && ((t.rook_rays[ti] & from_bb) == 0 || (t.rook_rays[ti] & opp_rq) == 0)
            {
                true
            } else {
                pos.see_ge(m, 0)
            }
        } else {
            pos.see_ge(m, 0)
        };

        let f_sub = piece_subnet_idx(pt, false);
        let t_sub = piece_subnet_idx(pt, good_see);
        out.from_slots[nm] = (f_sub * 64 + flip_from) as u16;
        out.to_slots[nm] = (t_sub * 64 + adj_to) as u16;

        // Lc0 1858 map: code 0 = plain/knight promo, 1 = rook, 2 = bishop, 3 = queen.
        let pr_code: u8 = if m.is_promo() {
            match m.promo_pt() {
                ROOK => 1,
                BISHOP => 2,
                QUEEN => 3,
                _ => 0,
            }
        } else {
            0
        };
        let key = (from_sq, to_sq, pr_code);
        for k in 0..lc0_n {
            if lc0_keys[k] == key {
                raw_p[nm] = lc0_probs[k];
                matched_prob += lc0_probs[k];
                matched += 1;
                break;
            }
        }
        nm += 1;
    }

    if nm == 0 || matched_prob < 0.85 {
        return None;
    }
    let inv = 65535.0f32 / matched_prob;
    for i in 0..nm {
        out.probs_u16[i] = (raw_p[i] * inv).round().clamp(0.0, 65535.0) as u16;
    }
    out.n_moves = nm as u8;
    Some((out, is_eg, matched, lc0_n))
}

fn run_v2(tar_paths: &[String], out_path: &Path) {
    assert_eq!(std::mem::size_of::<PolV2Record>(), 328);
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent).expect("create parent");
    }
    let mut w = BufWriter::with_capacity(
        16 * 1024 * 1024,
        File::create(out_path).expect("create v2 shard"),
    );
    let t0 = Instant::now();
    let mut buf = Vec::with_capacity(512 * 1024);
    let mut chunks = 0usize;
    let mut read_pos = 0usize;
    let mut kept = 0usize;

    for tp in tar_paths {
        let file = File::open(tp).expect("open tar");
        let mut archive = Archive::new(file);
        for entry_res in archive.entries().expect("tar entries") {
            let entry = match entry_res {
                Ok(e) => e,
                Err(_) => continue,
            };
            let ok = entry
                .path()
                .ok()
                .and_then(|p| p.extension().map(|e| e == "gz"))
                .unwrap_or(false);
            if !ok {
                continue;
            }
            buf.clear();
            let mut gz = GzDecoder::new(entry);
            if gz.read_to_end(&mut buf).is_err() {
                continue;
            }
            chunks += 1;
            let mut off = 0usize;
            while off + V6_REC_BYTES <= buf.len() {
                let rec = &buf[off..off + V6_REC_BYTES];
                off += V6_REC_BYTES;
                read_pos += 1;
                if let Some(out) = encode_v6_v2(rec) {
                    w.write_all(out.as_bytes()).expect("write v2");
                    kept += 1;
                    if kept % 1_000_000 == 0 {
                        let dt = t0.elapsed().as_secs_f64();
                        eprintln!(
                            "lc02v2: chunks={chunks:>6} | read={read_pos:>9} | kept={kept:>9} | {:.0}k kept/s",
                            kept as f64 / dt / 1000.0
                        );
                    }
                }
            }
        }
    }
    w.flush().unwrap();
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "Done lc02v2: chunks={chunks} read={read_pos} kept={kept} in {dt:.2}s ({:.0}k kept/s) -> {}",
        kept as f64 / dt.max(1e-6) / 1000.0,
        out_path.display()
    );
}

fn main() {
    assert_eq!(std::mem::size_of::<SoftPShardRecord>(), 648);
    let args: Vec<String> = env::args().collect();
    if args.len() >= 4 && args[1] == "--v2-shard" {
        run_v2(&args[3..], Path::new(&args[2]));
        return;
    }
    if args.len() < 3 {
        eprintln!("Usage:");
        eprintln!("  lc02pshard <in.tar> <out_dir> [max_pos=0] [max_chunks=0]");
        eprintln!("  lc02pshard --v2-shard <out.v2shard> <in1.tar> [in2.tar ...]");
        std::process::exit(1);
    }
    let tar_path = &args[1];
    let out_dir = Path::new(&args[2]);
    let max_pos: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(0);
    let max_chunks: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);

    fs::create_dir_all(out_dir).expect("create out_dir");
    let mut mg_w = BufWriter::with_capacity(
        8 * 1024 * 1024,
        File::create(out_dir.join("mg_soft.pshard")).expect("create mg_soft.pshard"),
    );
    let mut eg_w = BufWriter::with_capacity(
        8 * 1024 * 1024,
        File::create(out_dir.join("eg_soft.pshard")).expect("create eg_soft.pshard"),
    );

    let file = File::open(tar_path).expect("open tar");
    let mut archive = Archive::new(file);
    let t0 = Instant::now();
    let mut buf = Vec::with_capacity(512 * 1024);
    let mut chunks = 0usize;
    let mut read_pos = 0usize;
    let mut kept_mg = 0usize;
    let mut kept_eg = 0usize;
    let mut sum_matched = 0usize;
    let mut sum_lc0 = 0usize;

    for entry_res in archive.entries().expect("tar entries") {
        let entry = match entry_res {
            Ok(e) => e,
            Err(_) => continue,
        };
        let path_ok = entry
            .path()
            .ok()
            .and_then(|p| p.extension().map(|e| e == "gz"))
            .unwrap_or(false);
        if !path_ok {
            continue;
        }
        buf.clear();
        let mut gz = GzDecoder::new(entry);
        if gz.read_to_end(&mut buf).is_err() {
            continue;
        }
        chunks += 1;
        let mut off = 0usize;
        while off + V6_REC_BYTES <= buf.len() {
            let rec = &buf[off..off + V6_REC_BYTES];
            off += V6_REC_BYTES;
            read_pos += 1;
            if let Some((out, is_eg, m, l)) = encode_v6_soft(rec) {
                sum_matched += m;
                sum_lc0 += l;
                if is_eg {
                    eg_w.write_all(out.as_bytes()).expect("write eg");
                    kept_eg += 1;
                } else {
                    mg_w.write_all(out.as_bytes()).expect("write mg");
                    kept_mg += 1;
                }
                let tot = kept_mg + kept_eg;
                if tot % 500_000 == 0 {
                    let dt = t0.elapsed().as_secs_f64();
                    eprintln!(
                        "lc02pshard: chunks={chunks:>6} | read={read_pos:>9} | kept={tot:>9} (MG={kept_mg}, EG={kept_eg}) | match={:.2}% | {:.0}k kept/s",
                        100.0 * sum_matched as f64 / sum_lc0.max(1) as f64,
                        tot as f64 / dt / 1000.0
                    );
                }
                if max_pos > 0 && tot >= max_pos {
                    break;
                }
            }
        }
        let tot = kept_mg + kept_eg;
        if (max_pos > 0 && tot >= max_pos) || (max_chunks > 0 && chunks >= max_chunks) {
            break;
        }
    }
    mg_w.flush().unwrap();
    eg_w.flush().unwrap();
    let dt = t0.elapsed().as_secs_f64();
    let tot = kept_mg + kept_eg;
    println!(
        "Done lc02pshard: chunks={chunks} read={read_pos} kept={tot} (MG={kept_mg}, EG={kept_eg}) match={:.2}% in {dt:.2}s ({:.0}k kept/s)",
        100.0 * sum_matched as f64 / sum_lc0.max(1) as f64,
        tot as f64 / dt.max(1e-6) / 1000.0
    );
}
