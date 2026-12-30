use sfbinpack::chess::color::Color;
use sfbinpack::chess::piecetype::PieceType;
use sfbinpack::chess::position::Position;
use sfbinpack::chess::r#move::MoveType;
use sfbinpack::CompressedTrainingDataEntryReader;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::time::Instant;

const PAD_IDX: u16 = 7680;
const POL_PAD_FEAT: u16 = 768;
const POL_MAX_MOVES: usize = 96;

#[repr(C)]
struct PShardRecord {
    feats: [u16; 32],
    from_slots: [u16; POL_MAX_MOVES],
    to_slots: [u16; POL_MAX_MOVES],
    n_feats: u8,
    n_moves: u8,
    target_idx: u8,
    dyn_u8: u8, // dynamism score * 100 in [0..250]
    pad: u32,
}

impl PShardRecord {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        // SAFETY: #[repr(C)] with zero padding holes (64 + 192 + 192 + 4 + 4 = 456 bytes).
        unsafe {
            std::slice::from_raw_parts(
                (self as *const Self) as *const u8,
                std::mem::size_of::<Self>(),
            )
        }
    }
}

#[inline]
fn pol_piece_subnet_idx(pt: usize, good_see: bool) -> usize {
    if pt == tempest::types::KING {
        10
    } else {
        pt * 2 + usize::from(good_see)
    }
}

fn encode_policy_record(fen: &str, target_uci: &str) -> Option<(PShardRecord, bool)> {
    use tempest::bitboard::tables;
    use tempest::movegen::MoveList;
    use tempest::position::Position as VPos;
    use tempest::types::*;

    let pos = VPos::from_fen(fen);
    let stm = pos.stm;
    let ksq = pos.king_sq[stm.idx()];
    let flip: u8 = if stm == Color::Black { 0x38 } else { 0 }
        | if (ksq & 7) <= 3 { 0x07 } else { 0 };

    let mut rec = PShardRecord {
        feats: [POL_PAD_FEAT; 32],
        from_slots: [0; POL_MAX_MOVES],
        to_slots: [0; POL_MAX_MOVES],
        n_feats: 0,
        n_moves: 0,
        target_idx: 255,
        dyn_u8: 0,
        pad: 0,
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
            rec.feats[nf] = (is_opp * 384 + pt * 64 + (sq ^ flip) as usize) as u16;
            nf += 1;
        }
    }
    rec.n_feats = nf as u8;

    let us_occ = pos.occ[stm.idx()];
    let pinned = pos.blockers_for_king(stm) & us_occ;
    let in_check = pos.in_check(stm);
    let dc_cands = pos.blockers_for_king(stm.flip()) & us_occ;
    let csq = pos.check_squares();

    let mut ml = MoveList::new();
    if in_check {
        pos.generate_evasions(&mut ml);
    } else {
        pos.generate_pseudo(&mut ml);
    }

    // Fast opp_att SEE pre-filter (identical to src/mcts.rs!)
    let opp = stm.flip();
    let opp_base = opp.idx() * 6;
    let opp_pawns = pos.bb[opp_base + PAWN];
    let opp_knights = pos.bb[opp_base + KNIGHT];
    let opp_bq = pos.bb[opp_base + BISHOP] | pos.bb[opp_base + QUEEN];
    let opp_rq = pos.bb[opp_base + ROOK] | pos.bb[opp_base + QUEEN];
    let t = tables();
    let full_occ = pos.occ[2];
    let mut opp_att = if opp == Color::White {
        ((opp_pawns & !tempest::bitboard::FILE_A) << 7)
            | ((opp_pawns & !tempest::bitboard::FILE_H) << 9)
    } else {
        ((opp_pawns & !tempest::bitboard::FILE_A) >> 9)
            | ((opp_pawns & !tempest::bitboard::FILE_H) >> 7)
    } | t.king[pos.king_sq[opp.idx()] as usize];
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
    let mut target_mv = Move::NULL;
    let mut target_good_see = true;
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

        let f_sub = pol_piece_subnet_idx(pt, false);
        let t_sub = pol_piece_subnet_idx(pt, good_see);
        rec.from_slots[nm] = (f_sub * 64 + flip_from) as u16;
        rec.to_slots[nm] = (t_sub * 64 + adj_to) as u16;
        if pos.format_uci_move(m) == target_uci {
            rec.target_idx = nm as u8;
            target_mv = m;
            target_good_see = good_see;
        }
        nm += 1;
    }

    if nm < 2 || rec.target_idx == 255 {
        return None;
    }
    rec.n_moves = nm as u8;

    // Dynamism score for target move (matches train_alnitak_policy.py!)
    let mut dyn_s = 0.0f32;
    if pos.gives_check_fast(target_mv, &csq, dc_cands) {
        dyn_s += 1.0;
    }
    if target_mv.is_promo() {
        dyn_s += 0.6;
    }
    let is_cap = target_mv.is_ep() || pos.board[target_mv.to() as usize] != EMPTY;
    if is_cap {
        dyn_s += 0.4;
        if !target_good_see {
            dyn_s += 1.2;
        }
    } else {
        let pt = piece_type(pos.board[target_mv.from() as usize]);
        if pt != KING && !target_good_see {
            dyn_s += 1.0;
        }
        let opp_king = pos.king_sq[opp.idx()] as usize;
        if (t.king[opp_king] & (1u64 << target_mv.to())) != 0 {
            dyn_s += 0.5;
        }
    }
    rec.dyn_u8 = (dyn_s.min(2.5) * 100.0).round() as u8;

    let majors = (pos.occ[2]
        & !(pos.bb[piece_index(Color::White, PAWN) as usize]
            | pos.bb[piece_index(Color::Black, PAWN) as usize]
            | pos.bb[piece_index(Color::White, KING) as usize]
            | pos.bb[piece_index(Color::Black, KING) as usize]))
        .count_ones();
    let is_eg = majors <= 6;
    Some((rec, is_eg))
}

fn convert_binpack_policy_shards(in_path: &str, out_dir: &str, max_pos: usize, stride: usize) {
    fs::create_dir_all(out_dir).expect("create out_dir");
    let file = File::open(in_path).expect("open binpack");
    let mut reader = CompressedTrainingDataEntryReader::new(file).expect("init binpack reader");

    let mg_path = Path::new(out_dir).join("mg_policy.pshard");
    let eg_path = Path::new(out_dir).join("eg_policy.pshard");
    let mut mg_w = BufWriter::with_capacity(4 * 1024 * 1024, File::create(&mg_path).expect("create mg"));
    let mut eg_w = BufWriter::with_capacity(4 * 1024 * 1024, File::create(&eg_path).expect("create eg"));

    let t0 = Instant::now();
    let mut total_read = 0usize;
    let mut mg_n = 0usize;
    let mut eg_n = 0usize;
    let stride = stride.max(1);

    while reader.has_next() {
        let e = reader.next();
        total_read += 1;
        if total_read % stride != 0 {
            continue;
        }
        if e.ply < 6 || e.score.abs() > 10_000 {
            continue;
        }
        let Ok(fen) = e.pos.fen() else { continue };
        let uci = sf_move_to_uci(e.mv);
        if let Some((rec, is_eg)) = encode_policy_record(&fen, &uci) {
            if is_eg {
                eg_w.write_all(rec.as_bytes()).expect("write eg");
                eg_n += 1;
            } else {
                mg_w.write_all(rec.as_bytes()).expect("write mg");
                mg_n += 1;
            }
            let tot = mg_n + eg_n;
            if tot % 500_000 == 0 {
                let dt = t0.elapsed().as_secs_f64();
                eprintln!(
                    "pshard: read {:>10} | mg {:>9} eg {:>9} | {:.0}k pos/s",
                    total_read,
                    mg_n,
                    eg_n,
                    tot as f64 / dt / 1000.0
                );
            }
            if max_pos > 0 && tot >= max_pos {
                break;
            }
        }
    }
    mg_w.flush().unwrap();
    eg_w.flush().unwrap();
    let dt = t0.elapsed().as_secs_f64();
    let tot = mg_n + eg_n;
    println!(
        "Done policy shards: read {} -> wrote {} MG + {} EG = {} positions in {:.2}s ({:.0}k pos/s)",
        total_read,
        mg_n,
        eg_n,
        tot,
        dt,
        tot as f64 / dt.max(0.001) / 1000.0
    );
}

#[rustfmt::skip]
const BUCKET_LAYOUT: [usize; 32] = [
    0, 1, 2, 3,
    4, 4, 5, 5,
    6, 6, 6, 6,
    7, 7, 7, 7,
    8, 8, 8, 8,
    8, 8, 8, 8,
    9, 9, 9, 9,
    9, 9, 9, 9,
];

const fn make_bucket_table() -> [usize; 64] {
    let file_map = [0usize, 1, 2, 3, 3, 2, 1, 0];
    let mut t = [0usize; 64];
    let mut sq = 0;
    while sq < 64 {
        t[sq] = BUCKET_LAYOUT[(sq / 8) * 4 + file_map[sq % 8]];
        sq += 1;
    }
    t
}

const BUCKET_TABLE: [usize; 64] = make_bucket_table();

#[repr(C)]
struct VShardRecord {
    stm_feats: [u16; 32],
    ntm_feats: [u16; 32],
    score: i16,
    wdl: u8,
    bucket: u8,
    pad: u32,
}

impl VShardRecord {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        // SAFETY: VShardRecord is #[repr(C)] with no padding holes (64+64+2+1+1+4 = 136 bytes).
        unsafe {
            std::slice::from_raw_parts(
                (self as *const Self) as *const u8,
                std::mem::size_of::<Self>(),
            )
        }
    }
}

#[inline]
fn encode_sf_pos(pos: &Position, score: i16, wdl: u8) -> Option<VShardRecord> {
    let occ = pos.occupied().bits();
    let n_pieces = occ.count_ones() as usize;
    if !(2..=32).contains(&n_pieces) {
        return None;
    }
    let stm = if pos.side_to_move() == Color::White { 0usize } else { 1usize };
    let wksq = pos.king_sq(Color::White).index() as usize;
    let bksq = pos.king_sq(Color::Black).index() as usize;

    let mut rec = VShardRecord {
        stm_feats: [PAD_IDX; 32],
        ntm_feats: [PAD_IDX; 32],
        score,
        wdl,
        bucket: ((n_pieces.saturating_sub(2)) / 4).min(7) as u8,
        pad: 0,
    };

    let pts = [
        (PieceType::Pawn, 0usize),
        (PieceType::Knight, 1),
        (PieceType::Bishop, 2),
        (PieceType::Rook, 3),
        (PieceType::Queen, 4),
        (PieceType::King, 5),
    ];

    for &(is_ntm, persp) in &[(false, stm), (true, stm ^ 1)] {
        let ksq = if persp == 0 { wksq } else { bksq };
        let ok = ksq ^ (persp * 56);
        let flip = if (ok & 7) > 3 { 7usize } else { 0usize };
        let bkt = BUCKET_TABLE[ok];
        let p_xor = (persp * 56) ^ flip;
        let dst = if is_ntm { &mut rec.ntm_feats } else { &mut rec.stm_feats };
        let mut idx = 0usize;

        for &(c_enum, c_idx) in &[(Color::White, 0usize), (Color::Black, 1usize)] {
            let them = usize::from(c_idx != persp);
            for &(pt_enum, pt_idx) in &pts {
                let mut bb = pos.pieces_bb_color(c_enum, pt_enum).bits();
                let base = bkt * 768 + them * 384 + pt_idx * 64;
                while bb != 0 {
                    let sq = bb.trailing_zeros() as usize;
                    bb &= bb - 1;
                    if idx < 32 {
                        dst[idx] = (base + (sq ^ p_xor)) as u16;
                        idx += 1;
                    }
                }
            }
        }
    }
    Some(rec)
}

fn convert_binpack(in_path: &str, out_dir: &str, max_pos: usize, shard_size: usize) {
    fs::create_dir_all(out_dir).expect("create out_dir");
    let file = File::open(in_path).expect("open binpack");
    let mut reader = CompressedTrainingDataEntryReader::new(file).expect("init binpack reader");

    let t0 = Instant::now();
    let mut total_read = 0usize;
    let mut total_written = 0usize;
    let mut shard_idx = 0usize;
    let mut in_shard = 0usize;

    let open_shard = |idx: usize| -> BufWriter<File> {
        let p = Path::new(out_dir).join(format!("shard_{:04}.vshard", idx));
        BufWriter::with_capacity(4 * 1024 * 1024, File::create(p).expect("create shard"))
    };
    let mut writer = open_shard(shard_idx);

    while reader.has_next() {
        let e = reader.next();
        total_read += 1;

        // Standard Bullet/SF quality filters: skip opening plies, mate scores,
        // checks, and tactical moves (captures/promotions).
        if e.ply < 8 || e.score.abs() > 10_000 {
            continue;
        }
        let stm_c = e.pos.side_to_move();
        if e.pos.is_checked(stm_c) {
            continue;
        }
        let is_promo = e.mv.mtype() == MoveType::Promotion;
        let is_ep = e.mv.mtype() == MoveType::EnPassant;
        let is_cap = is_ep || e.pos.piece_at(e.mv.to()).piece_type() != PieceType::None;
        if is_cap || is_promo {
            continue;
        }

        let wdl: u8 = match e.result {
            r if r > 0 => 2,
            r if r < 0 => 0,
            _ => 1,
        };
        if let Some(rec) = encode_sf_pos(&e.pos, e.score, wdl) {
            writer.write_all(rec.as_bytes()).expect("write rec");
            total_written += 1;
            in_shard += 1;
            if in_shard >= shard_size {
                writer.flush().unwrap();
                shard_idx += 1;
                in_shard = 0;
                writer = open_shard(shard_idx);
            }
            if total_written % 2_000_000 == 0 {
                let dt = t0.elapsed().as_secs_f64();
                eprintln!(
                    "read {:>10} | kept {:>10} ({:.1}%) | {:.0}k kept/s",
                    total_read,
                    total_written,
                    100.0 * total_written as f64 / total_read as f64,
                    total_written as f64 / dt / 1000.0
                );
            }
            if max_pos > 0 && total_written >= max_pos {
                break;
            }
        }
    }
    writer.flush().unwrap();
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "Done: read {} -> kept {} positions across {} shard(s) in {:.2}s ({:.0}k kept/s)",
        total_read,
        total_written,
        shard_idx + 1,
        dt,
        total_written as f64 / dt.max(0.001) / 1000.0
    );
}

fn convert_epd(in_path: &str, out_path: &str, max_pos: usize) {
    if let Some(parent) = Path::new(out_path).parent() {
        fs::create_dir_all(parent).ok();
    }
    let file = File::open(in_path).expect("open epd");
    let reader = BufReader::with_capacity(4 * 1024 * 1024, file);
    let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, File::create(out_path).expect("create vshard"));

    let t0 = Instant::now();
    let mut kept = 0usize;
    for line in reader.lines().map_while(Result::ok) {
        let mut it = line.split_whitespace();
        let (Some(board), Some(stm_s)) = (it.next(), it.next()) else { continue };
        let res_white: i32 = if line.contains("1-0") {
            2
        } else if line.contains("0-1") {
            0
        } else if line.contains("1/2-1/2") {
            1
        } else {
            continue;
        };
        let fen = format!("{board} {stm_s} - - 0 1");
        let Ok(pos) = Position::from_fen(&fen) else { continue };
        let wdl = if stm_s == "w" { res_white as u8 } else { (2 - res_white) as u8 };
        if let Some(rec) = encode_sf_pos(&pos, 0, wdl) {
            writer.write_all(rec.as_bytes()).expect("write rec");
            kept += 1;
            if max_pos > 0 && kept >= max_pos {
                break;
            }
        }
    }
    writer.flush().unwrap();
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "Done EPD: wrote {} positions -> {} in {:.2}s ({:.0}k pos/s)",
        kept,
        out_path,
        dt,
        kept as f64 / dt.max(0.001) / 1000.0
    );
}

fn sf_move_to_uci(mv: sfbinpack::chess::r#move::Move) -> String {
    let from = mv.from().index();
    let to = if mv.mtype() == MoveType::Castle {
        // sfbinpack encodes castling as king-captures-rook (e1h1, e1a1, e8h8, e8a8)
        let rank_base = from & !7;
        if (mv.to().index() & 7) > (from & 7) {
            rank_base + 6 // g-file (O-O)
        } else {
            rank_base + 2 // c-file (O-O-O)
        }
    } else {
        mv.to().index()
    };
    let sq_str = |s: u32| -> [u8; 2] { [b'a' + (s & 7) as u8, b'1' + (s >> 3) as u8] };
    let f = sq_str(from);
    let t = sq_str(to);
    let mut s = String::with_capacity(5);
    s.push(f[0] as char);
    s.push(f[1] as char);
    s.push(t[0] as char);
    s.push(t[1] as char);
    if mv.mtype() == MoveType::Promotion {
        let p = match mv.promoted_piece().piece_type() {
            PieceType::Knight => 'n',
            PieceType::Bishop => 'b',
            PieceType::Rook => 'r',
            _ => 'q',
        };
        s.push(p);
    }
    s
}

fn convert_binpack_policy(in_path: &str, out_path: &str, max_pos: usize, stride: usize) {
    if let Some(parent) = Path::new(out_path).parent() {
        fs::create_dir_all(parent).ok();
    }
    let file = File::open(in_path).expect("open binpack");
    let mut reader = CompressedTrainingDataEntryReader::new(file).expect("init binpack reader");
    let mut writer =
        BufWriter::with_capacity(4 * 1024 * 1024, File::create(out_path).expect("create policy tsv"));

    let t0 = Instant::now();
    let mut total_read = 0usize;
    let mut kept = 0usize;
    let stride = stride.max(1);

    while reader.has_next() {
        let e = reader.next();
        total_read += 1;
        if total_read % stride != 0 {
            continue;
        }
        // Keep captures, checks, promotions, and sacrifices (unlike value training!),
        // only skipping very early book plies and trivial mate-score blowouts.
        if e.ply < 6 || e.score.abs() > 10_000 {
            continue;
        }
        let Ok(fen) = e.pos.fen() else { continue };
        let uci = sf_move_to_uci(e.mv);
        writeln!(writer, "{fen}\t{uci}").expect("write tsv");
        kept += 1;
        if kept % 500_000 == 0 {
            let dt = t0.elapsed().as_secs_f64();
            eprintln!(
                "policy: read {:>10} | kept {:>10} | {:.0}k kept/s",
                total_read,
                kept,
                kept as f64 / dt / 1000.0
            );
        }
        if max_pos > 0 && kept >= max_pos {
            break;
        }
    }
    writer.flush().unwrap();
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "Done policy TSV: read {} -> wrote {} positions -> {} in {:.2}s ({:.0}k pos/s)",
        total_read,
        kept,
        out_path,
        dt,
        kept as f64 / dt.max(0.001) / 1000.0
    );
}

fn convert_binpack_mcts_value(
    in_path: &str,
    out_dir: &str,
    max_pos: usize,
    shard_size: usize,
    stride: usize,
) {
    fs::create_dir_all(out_dir).expect("create out_dir");
    let file = File::open(in_path).expect("open binpack");
    let mut reader = CompressedTrainingDataEntryReader::new(file).expect("init binpack reader");

    let t0 = Instant::now();
    let mut total_read = 0usize;
    let mut total_written = 0usize;
    let mut shard_idx = 0usize;
    let mut in_shard = 0usize;
    let stride = stride.max(1);

    let open_shard = |idx: usize| -> BufWriter<File> {
        let p = Path::new(out_dir).join(format!("mcts_shard_{:04}.vshard", idx));
        BufWriter::with_capacity(4 * 1024 * 1024, File::create(p).expect("create shard"))
    };
    let mut writer = open_shard(shard_idx);

    while reader.has_next() {
        let e = reader.next();
        total_read += 1;
        if total_read % stride != 0 {
            continue;
        }
        // UNFILTERED for MCTS-native value training: intentionally KEEP captures,
        // checks, promotions, and tactical mid-exchange positions so 0-ply MCTS
        // leaves learn tactical truth directly without needing QSearch!
        if e.ply < 6 || e.score.abs() > 10_000 {
            continue;
        }
        let wdl: u8 = match e.result {
            r if r > 0 => 2,
            r if r < 0 => 0,
            _ => 1,
        };
        if let Some(rec) = encode_sf_pos(&e.pos, e.score, wdl) {
            writer.write_all(rec.as_bytes()).expect("write rec");
            total_written += 1;
            in_shard += 1;
            if in_shard >= shard_size {
                writer.flush().unwrap();
                shard_idx += 1;
                in_shard = 0;
                writer = open_shard(shard_idx);
            }
            if total_written % 2_000_000 == 0 {
                let dt = t0.elapsed().as_secs_f64();
                eprintln!(
                    "mcts-val: read {:>10} | kept {:>10} ({:.1}%) | {:.0}k kept/s",
                    total_read,
                    total_written,
                    100.0 * total_written as f64 / total_read as f64,
                    total_written as f64 / dt / 1000.0
                );
            }
            if max_pos > 0 && total_written >= max_pos {
                break;
            }
        }
    }
    writer.flush().unwrap();
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "Done MCTS value shards: read {} -> kept {} unfiltered positions across {} shard(s) in {:.2}s ({:.0}k kept/s)",
        total_read,
        total_written,
        shard_idx + 1,
        dt,
        total_written as f64 / dt.max(0.001) / 1000.0
    );
}

fn main() {
    assert_eq!(std::mem::size_of::<VShardRecord>(), 136);
    assert_eq!(std::mem::size_of::<PShardRecord>(), 456);
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("Usage:");
        eprintln!("  binpack2vshard --binpack <in.binpack> <out_dir> [max_pos=0] [shard_size=4000000]");
        eprintln!("  binpack2vshard --mcts-value <in.binpack> <out_dir> [max_pos=0] [shard_size=4000000] [stride=2]");
        eprintln!("  binpack2vshard --epd <in.epd> <out.vshard> [max_pos=0]");
        eprintln!("  binpack2vshard --policy-tsv <in.binpack> <out.tsv> [max_pos=0] [stride=4]");
        eprintln!("  binpack2vshard --policy-shard <in.binpack> <out_dir> [max_pos=0] [stride=4]");
        std::process::exit(1);
    }
    match args[1].as_str() {
        "--binpack" => {
            let max_pos = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);
            let shard_size = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(4_000_000);
            convert_binpack(&args[2], &args[3], max_pos, shard_size);
        }
        "--mcts-value" => {
            let max_pos = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);
            let shard_size = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(4_000_000);
            let stride = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(2);
            convert_binpack_mcts_value(&args[2], &args[3], max_pos, shard_size, stride);
        }
        "--epd" => {
            let max_pos = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);
            convert_epd(&args[2], &args[3], max_pos);
        }
        "--policy-tsv" => {
            let max_pos = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);
            let stride = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(4);
            convert_binpack_policy(&args[2], &args[3], max_pos, stride);
        }
        "--policy-shard" => {
            let max_pos = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);
            let stride = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(4);
            convert_binpack_policy_shards(&args[2], &args[3], max_pos, stride);
        }
        other => {
            eprintln!("Unknown mode: {other}");
            std::process::exit(1);
        }
    }
}
