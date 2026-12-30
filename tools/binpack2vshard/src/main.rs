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
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("Usage:");
        eprintln!("  binpack2vshard --binpack <in.binpack> <out_dir> [max_pos=0] [shard_size=4000000]");
        eprintln!("  binpack2vshard --mcts-value <in.binpack> <out_dir> [max_pos=0] [shard_size=4000000] [stride=2]");
        eprintln!("  binpack2vshard --epd <in.epd> <out.vshard> [max_pos=0]");
        eprintln!("  binpack2vshard --policy-tsv <in.binpack> <out.tsv> [max_pos=0] [stride=4]");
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
        other => {
            eprintln!("Unknown mode: {other}");
            std::process::exit(1);
        }
    }
}
