//! UCI shell: protocol, time controls, perft/divide, bench.

use crate::movegen::MoveList;
use crate::perft;
use crate::position::Position;
use crate::search::{Limits, Searcher, PONDERING, STOP_REQUESTED};
use std::io::{self, BufRead, Write};
use std::sync::atomic::Ordering;
use std::sync::mpsc;

struct Engine {
    pos: Position,
    searcher: Option<Searcher>,
    hash_mb: usize,
    hash_dirty: bool,
    threads: usize,
    multi_pv: usize,
    move_overhead_ms: u64,
    own_book: bool,
    book_best_move: bool,
    book_depth: u16,
    book: Option<crate::book::PolyglotBook>,
    chess960: bool,
    search_params: crate::search::SearchParams,
    use_mcts: bool,
    mcts_qsearch: bool,
    mcts_scout: bool,
    mcts_cpuct: i32,
    mcts_root_cpuct: i32,
    mcts_cpuct_factor: i32,
    mcts_fpu: i32,
    mcts_root_fpu: i32,
    mcts_policy_temp: i32,
    mcts_dynamism: i32,
    /// Set while a search is running on the worker thread.
    searching: bool,
}

impl Engine {
    fn new() -> Engine {
        Engine {
            pos: Position::startpos(),
            searcher: Some(Searcher::new(16)),
            hash_mb: 16,
            hash_dirty: false,
            threads: 1,
            multi_pv: 1,
            move_overhead_ms: 25,
            own_book: false,
            book_best_move: false,
            book_depth: 20,
            book: None,
            chess960: false,
            search_params: crate::search::SearchParams::default(),
            use_mcts: false,
            mcts_qsearch: false,
            mcts_scout: false,
            mcts_cpuct: 109,
            mcts_root_cpuct: 121,
            mcts_cpuct_factor: 159,
            mcts_fpu: 16,
            mcts_root_fpu: 11,
            mcts_policy_temp: 102,
            mcts_dynamism: 51,
            searching: false,
        }
    }

    fn set_position(&mut self, toks: &[&str]) {
        let mut idx;
        match toks.get(1).copied() {
            Some("startpos") => {
                self.pos = Position::startpos();
                self.pos.chess960 = self.chess960;
                idx = 2;
            }
            Some("fen") => {
                let mut fen_parts: Vec<&str> = Vec::new();
                idx = 2;
                while idx < toks.len() && toks[idx] != "moves" {
                    fen_parts.push(toks[idx]);
                    idx += 1;
                }
                if fen_parts.is_empty() {
                    eprintln!("info string missing fen");
                    return;
                }
                self.pos = Position::from_fen(&fen_parts.join(" "));
                if self.chess960 {
                    self.pos.chess960 = true;
                }
            }
            _ => return,
        }
        if toks.get(idx).copied() == Some("moves") {
            for mv in &toks[idx + 1..] {
                match self.pos.parse_uci_move(mv) {
                    Some(m) => self.pos.make_move(m),
                    None => {
                        eprintln!("info string illegal move {}", mv);
                        break;
                    }
                }
            }
        }
    }

    fn parse_go(&self, toks: &[&str]) -> Limits {
        let mut l = Limits::default();
        let mut i = 1;
        while i < toks.len() {
            let num = |t: usize| -> Option<i64> { toks.get(t).and_then(|s| s.parse().ok()) };
            match toks[i] {
                "depth" => {
                    l.depth = num(i + 1).map(|v| v.max(1) as u32);
                    i += 1;
                }
                "nodes" => {
                    l.nodes = num(i + 1).map(|v| v.max(1) as u64);
                    i += 1;
                }
                "movetime" => {
                    l.movetime = num(i + 1).map(|v| v.max(1) as u64);
                    i += 1;
                }
                "mate" => {
                    l.mate = num(i + 1).map(|v| v.max(1) as u32);
                    i += 1;
                }
                "wtime" => {
                    l.wtime = num(i + 1);
                    i += 1;
                }
                "btime" => {
                    l.btime = num(i + 1);
                    i += 1;
                }
                "winc" => {
                    l.winc = num(i + 1);
                    i += 1;
                }
                "binc" => {
                    l.binc = num(i + 1);
                    i += 1;
                }
                "movestogo" => {
                    l.movestogo = num(i + 1).map(|v| v.max(1) as u32);
                    i += 1;
                }
                "infinite" => l.infinite = true,
                "ponder" => l.ponder = true,
                "searchmoves" => {
                    while i + 1 < toks.len() {
                        let next = toks[i + 1];
                        if matches!(
                            next,
                            "depth"
                                | "nodes"
                                | "movetime"
                                | "mate"
                                | "wtime"
                                | "btime"
                                | "winc"
                                | "binc"
                                | "movestogo"
                                | "infinite"
                                | "ponder"
                        ) {
                            break;
                        }
                        if let Some(m) = self.pos.parse_uci_move(next) {
                            if !l.searchmoves.contains(&m) {
                                l.searchmoves.push(m);
                            }
                        }
                        i += 1;
                    }
                }
                _ => {}
            }
            i += 1;
        }
        l
    }

    fn go(&mut self, toks: &[&str], tx: &mpsc::Sender<Searcher>) {
        let sub = toks.get(1).copied().unwrap_or("");
        if sub == "perft" || sub == "divide" {
            let depth: u32 = toks.get(2).and_then(|s| s.parse().ok()).unwrap_or(1);
            let t = std::time::Instant::now();
            let n = if sub == "perft" {
                perft::perft(&mut self.pos, depth)
            } else {
                perft::divide(&mut self.pos, depth)
            };
            let el = t.elapsed().as_secs_f64();
            println!(
                "nodes {} time {:.3}s nps {:.0}",
                n,
                el,
                n as f64 / el.max(1e-9)
            );
            return;
        }

        let limits = self.parse_go(toks);
        // Consult Polyglot opening book in played games (skip in analysis / ponder / MultiPV / searchmoves / mate).
        if self.own_book
            && !limits.infinite
            && !limits.ponder
            && limits.mate.is_none()
            && limits.searchmoves.is_empty()
            && self.multi_pv <= 1
            && self.pos.fullmove <= self.book_depth
        {
            if let Some(ref bk) = self.book {
                if let Some(bm) = bk.probe(&self.pos, self.book_best_move) {
                    let s = self.pos.format_uci_move(bm);
                    println!("info string book move {}", s);
                    println!("bestmove {}", s);
                    io::stdout().flush().ok();
                    return;
                }
            }
        }
        PONDERING.store(limits.ponder, Ordering::Release);
        let mut pos = self.pos.clone();
        // Move the real searcher to the worker; it returns through the
        // channel so the TT and history survive into the next search.
        let mut searcher = self.searcher.take().expect("searcher missing");
        self.searching = true;
        let tx = tx.clone();
        std::thread::Builder::new()
            .stack_size(8 * 1024 * 1024)
            .spawn(move || {
                crate::search::set_high_qos();
                let (mv, _score) = searcher.search(&mut pos, limits);
                let out_line = if let Some(pm) = searcher.best_ponder_move(&pos, mv) {
                    let mv_str = pos.format_uci_move(mv);
                    let mut post = pos.clone();
                    post.make_move(mv);
                    format!("bestmove {} ponder {}", mv_str, post.format_uci_move(pm))
                } else {
                    format!("bestmove {}", pos.format_uci_move(mv))
                };
                // Return searcher BEFORE printing `bestmove` so a GUI sending
                // `ucinewgame`/`setoption` immediately after `bestmove` never races.
                let _ = tx.send(searcher);
                println!("{}", out_line);
                io::stdout().flush().ok();
            })
            .expect("spawn search thread");
    }

    fn bench(&mut self, depth: u32) {
        const FENS: [&str; 16] = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
            "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQ1RK1 w - - 0 8",
            "r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ - 3 8",
            "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB4P/R4RK1 w - - 0 1",
            "1k1r4/pp1b1R2/3q2pp/4p3/2B5/4Q3/PPP2B2/2K5 b - - 0 1",
            "6k1/5pp1/p2p3p/1p1P4/2r1P3/P1R3PP/1P3PK1/8 w - - 0 1",
            "8/5pk1/6p1/3P3p/1P6/5K1P/6P1/8 w - - 0 1",
            "r2q1rk1/1b1nbppp/p2p1n2/1pp1p3/3PP3/1BP2N1P/PP1N1PP1/R1BQR1K1 w - - 0 11",
            "3r2k1/pb2qppp/1pn1pn2/2p5/2PP4/1PB1PN2/P2NBPPP/2RQ1RK1 w - - 0 13",
            "5rk1/1p3ppp/p2b1q2/3p4/3P4/1P1Q1N2/P4PPP/2R3K1 b - - 0 22",
            "bbqnnrkr/pppppppp/8/8/8/8/PPPPPPPP/BBQNNRKR w KQkq - 0 1",
        ];
        let searcher = self.searcher.as_mut().expect("searcher missing");
        searcher.new_game();
        let start = std::time::Instant::now();
        let mut total = 0u64;
        for fen in FENS {
            self.pos = Position::from_fen(fen);
            let limits = Limits {
                depth: Some(depth),
                ..Default::default()
            };
            let _ = searcher.search(&mut self.pos, limits);
            total += searcher.nodes;
        }
        let el = start.elapsed().as_secs_f64();
        let nps = total as f64 / el.max(1e-9);
        println!("{} nodes {:.0} nps", total, nps);
        println!("bench nodes {} time {:.3}s nps {:.0}", total, el, nps);
    }

    fn legal_moves_count(&self) -> usize {
        let mut pos = self.pos.clone();
        let mut ml = MoveList::new();
        pos.generate_pseudo(&mut ml);
        let mut n = 0;
        for i in 0..ml.len {
            let m = ml.get(i);
            pos.make_move(m);
            if !pos.in_check(pos.stm.flip()) {
                n += 1;
            }
            pos.unmake_move(m);
        }
        n
    }
}

/// Load whichever evaluation backend matches `path`: a Patricia directory, an
/// SF15/SF18 network file, or `none`.  File loads try the SF15 parser first and
/// fall back to the SF18 backend, so one `EvalFile` option covers both.
fn load_eval_path(path: &str) {
    if path == "none" {
        crate::nnue::unload();
        crate::screlu::unload();
        crate::v5::unload();
        crate::patricia::unload();
        #[cfg(feature = "eval-sf18")]
        crate::sf18::unload();
        println!("info string nnue unloaded");
        return;
    }
    if std::path::Path::new(path).is_dir() {
        crate::nnue::unload();
        crate::screlu::unload();
        crate::v5::unload();
        #[cfg(feature = "eval-sf18")]
        crate::sf18::unload();
        match crate::patricia::load_dir(path) {
            Ok(()) => println!("info string patricia loaded {}", path),
            Err(e) => eprintln!("info string {e}"),
        }
        return;
    }

    let is_v5 = std::fs::metadata(path)
        .map(|m| crate::v5::is_v5_size(m.len()))
        .unwrap_or(false)
        || std::fs::File::open(path)
            .and_then(|mut f| {
                use std::io::Read;
                let mut magic = [0u8; 8];
                f.read_exact(&mut magic)?;
                Ok(&magic == crate::v5::MAGIC || &magic == crate::v5::MAGIC_RES)
            })
            .unwrap_or(false);
    if is_v5 {
        crate::patricia::unload();
        crate::nnue::unload();
        crate::screlu::unload();
        crate::chromatique::unload();
        #[cfg(feature = "eval-sf18")]
        crate::sf18::unload();
        match crate::v5::load(path) {
            Ok((hl, l1, l2)) => {
                println!("info string v5 deep-head loaded {} ({}->{}-{}->1)", path, hl, l1, l2);
            }
            Err(e) => eprintln!("info string {e}"),
        }
        return;
    }

    if let Ok(meta) = std::fs::metadata(path) {
        if crate::screlu::is_screlu_size(meta.len()) {
            crate::patricia::unload();
            crate::nnue::unload();
            crate::v5::unload();
            crate::chromatique::unload();
            #[cfg(feature = "eval-sf18")]
            crate::sf18::unload();
            match crate::screlu::load(path) {
                Ok(()) => println!("info string screlu loaded {}", path),
                Err(e) => eprintln!("info string {e}"),
            }
            return;
        }
    }

    crate::patricia::unload();
    crate::screlu::unload();
    match crate::nnue::load(path) {
        Ok(()) => {
            #[cfg(feature = "eval-sf18")]
            crate::sf18::unload();
            println!("info string nnue loaded {}", path);
        }
        Err(e) => {
            #[cfg(feature = "eval-sf18")]
            match crate::sf18::load(path) {
                Ok(()) => {
                    crate::nnue::unload();
                    println!("info string sf18 loaded {}", path);
                }
                Err(e2) => eprintln!("info string {e}; {e2}"),
            }
            #[cfg(not(feature = "eval-sf18"))]
            eprintln!("info string {e}");
        }
    }
}

pub fn run_bench(depth: Option<u32>) {
    #[cfg(feature = "embed-screlu")]
    if let Err(e) = crate::screlu::load_embedded() {
        eprintln!("info string {e}");
    }
    #[cfg(feature = "embed-patricia")]
    if let Err(e) = crate::patricia::load_embedded() {
        eprintln!("info string {e}");
    }
    #[cfg(feature = "embed-net")]
    if let Err(e) = crate::nnue::load_embedded() {
        eprintln!("info string {e}");
    }
    #[cfg(feature = "embed-net")]
    if let Err(e) = crate::chromatique::load() {
        eprintln!("info string chromatique load failed: {e}");
    }
    let _ = crate::magics::magics();
    let _ = crate::eval::tables();
    let _ = crate::bitboard::tables();
    let mut eng = Engine::new();
    eng.bench(depth.unwrap_or(12).clamp(1, 30));
}

/// Case-insensitive UCI `setoption name <name...> [value <val...>]` parser.
fn parse_setoption(toks: &[&str]) -> Option<(String, String)> {
    if toks.len() < 3 || !toks[1].eq_ignore_ascii_case("name") {
        return None;
    }
    let mut val_idx = toks.len();
    for i in 2..toks.len() {
        if toks[i].eq_ignore_ascii_case("value") {
            val_idx = i;
            break;
        }
    }
    if val_idx <= 2 {
        return None;
    }
    let name = toks[2..val_idx].join(" ").to_ascii_lowercase();
    let val = if val_idx + 1 < toks.len() {
        toks[val_idx + 1..].join(" ")
    } else {
        String::new()
    };
    Some((name, val))
}

pub fn run() {
    // The packaged `embed-net` build ships the base net inside the binary, so it
    // plays at NNUE strength with no `EvalFile` setup. Safe before `uci`: the
    // protocol is idle until the GUI sends its first command.
    #[cfg(feature = "embed-screlu")]
    if let Err(e) = crate::screlu::load_embedded() {
        eprintln!("info string {e}");
    }
    #[cfg(feature = "embed-patricia")]
    if let Err(e) = crate::patricia::load_embedded() {
        eprintln!("info string {e}");
    }
    #[cfg(feature = "embed-net")]
    if let Err(e) = crate::nnue::load_embedded() {
        eprintln!("info string {e}");
    }
    // Chromatique experiment backend: embedded weights, takes precedence in
    // snapshot() under embed-net. Disable at runtime via ChromatEval=false.
    #[cfg(feature = "embed-net")]
    if let Err(e) = crate::chromatique::load() {
        eprintln!("info string chromatique load failed: {e}");
    }

    // Build the generated tables before the protocol loop: lazily initialising
    // magics inside the first search made `go` appear to take most of a second.
    let _ = crate::magics::magics();
    let _ = crate::eval::tables();
    let _ = crate::bitboard::tables();

    let stdin = io::stdin();
    let mut handle = stdin.lock();
    let (done_tx, done_rx) = mpsc::channel::<Searcher>();
    let mut line = String::new();
    let mut eng = Engine::new();

    loop {
        line.clear();
        if handle.read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let toks: Vec<&str> = line.split_whitespace().collect();
        if toks.is_empty() {
            continue;
        }
        // Reap a finished worker before dispatching the next command so
        // `ucinewgame` / `setoption` right after `bestmove` always see `searcher`.
        if eng.searching {
            if let Ok(s) = done_rx.try_recv() {
                eng.searcher = Some(s);
                eng.searching = false;
            }
        }
        match toks[0] {
            "uci" => {
                #[cfg(feature = "embed-patricia")]
                println!("id name Tempest B (Patricia seed) 0.1.0");
                #[cfg(all(feature = "eval-sf18", not(feature = "embed-patricia")))]
                println!("id name Tempest A (SF18) 0.1.0");
                #[cfg(all(
                    feature = "embed-net",
                    not(any(feature = "embed-patricia", feature = "eval-sf18", feature = "embed-screlu"))
                ))]
                println!("id name Chromatique F");
                #[cfg(all(
                    not(feature = "embed-net"),
                    not(feature = "embed-patricia"),
                    not(feature = "eval-sf18")
                ))]
                println!("id name Vesper 1.3.0");
                println!("id author lusolitaire-dot & Antigravity");
                println!("option name Hash type spin default 16 min 1 max 16384");
                println!("option name Clear Hash type button");
                println!("option name Threads type spin default 1 min 1 max 64");
                println!("option name MultiPV type spin default 1 min 1 max 64");
                println!("option name Ponder type check default false");
                println!("option name OwnBook type check default false");
                println!("option name BookFile type string default <empty>");
                println!("option name BookBestMove type check default false");
                println!("option name BookDepth type spin default 20 min 1 max 100");
                println!("option name Move Overhead type spin default 25 min 0 max 1000");
                println!("option name ScreluScale type spin default 160 min 100 max 600");
                println!("option name UCI_Chess960 type check default false");
                println!("option name UCI_ShowWDL type check default false");
                println!("option name SyzygyPath type string default <empty>");
                println!("option name SyzygyProbeDepth type spin default 1 min 1 max 100");
                println!("option name SyzygyProbeLimit type spin default 7 min 0 max 7");
                println!("option name Syzygy50MoveRule type check default true");
                println!("option name SearchParams type string default <defaults>");
                println!("option name UseMCTS type check default false");
                println!("option name MctsQsearch type check default false");
                println!("option name MctsScout type check default false");
                println!("option name MctsPolicyDir type string default <empty>");
                println!("option name MctsPolicyV2File type string default <empty>");
                println!("option name MctsValueFile type string default <empty>");
                println!("option name MctsCpuct type spin default 109 min 50 max 400");
                println!("option name MctsRootCpuct type spin default 121 min 50 max 400");
                println!("option name MctsCpuctFactor type spin default 159 min 0 max 600");
                println!("option name MctsFpu type spin default 16 min 0 max 80");
                println!("option name MctsRootFpu type spin default 11 min 0 max 60");
                println!("option name MctsPolicyTemp type spin default 102 min 30 max 200");
                println!("option name MctsDynamism type spin default 51 min 0 max 100");
                #[cfg(any(feature = "embed-net", feature = "embed-screlu"))]
                println!("option name EvalFile type string default <embedded>");
                #[cfg(not(any(feature = "embed-net", feature = "embed-screlu")))]
                println!("option name EvalFile type string default <empty>");
                #[cfg(feature = "embed-net")]
                println!("option name ChromatEval type check default true");
                println!("uciok");
            }
            "isready" => println!("readyok"),
            "ucinewgame" => {
                while eng.searching {
                    PONDERING.store(false, Ordering::Release);
                    STOP_REQUESTED.store(true, Ordering::Relaxed);
                    if let Ok(s) = done_rx.recv() {
                        eng.searcher = Some(s);
                    }
                    eng.searching = false;
                }
                STOP_REQUESTED.store(false, Ordering::Relaxed);
                if let Some(s) = eng.searcher.as_mut() {
                    s.new_game();
                }
            }
            "setoption" => {
                if let Some((name, val)) = parse_setoption(&toks) {
                    let is_true = val.eq_ignore_ascii_case("true");
                    match name.as_str() {
                        "hash" => {
                            if let Ok(v) = val.parse::<usize>() {
                                let clamped = v.clamp(1, 16384);
                                if clamped != eng.hash_mb {
                                    eng.hash_mb = clamped;
                                    if eng.searching {
                                        eng.hash_dirty = true;
                                        println!("info string Hash applies from the next search");
                                    } else if let Some(s) = eng.searcher.as_mut() {
                                        s.resize(eng.hash_mb);
                                    }
                                }
                            }
                        }
                        "clear hash" => {
                            if !eng.searching {
                                if let Some(s) = eng.searcher.as_mut() {
                                    s.new_game();
                                }
                            }
                        }
                        "multipv" => {
                            if let Ok(v) = val.parse::<usize>() {
                                eng.multi_pv = v.clamp(1, 64);
                                if !eng.searching {
                                    if let Some(s) = eng.searcher.as_mut() {
                                        s.multi_pv = eng.multi_pv;
                                    }
                                }
                            }
                        }
                        "ponder" => {
                            // Ponder is activated per-search via `go ponder` + `ponderhit`.
                        }
                        "ownbook" => eng.own_book = is_true,
                        "bookbestmove" => eng.book_best_move = is_true,
                        "bookdepth" => {
                            if let Ok(v) = val.parse::<u16>() {
                                eng.book_depth = v.clamp(1, 100);
                            }
                        }
                        "bookfile" => {
                            if val.is_empty()
                                || val == "<empty>"
                                || val.eq_ignore_ascii_case("none")
                            {
                                eng.book = None;
                                println!("info string book unloaded");
                            } else {
                                match crate::book::PolyglotBook::load(&val) {
                                    Ok(bk) => {
                                        println!(
                                            "info string book loaded {} ({} entries)",
                                            val,
                                            bk.len()
                                        );
                                        eng.book = Some(bk);
                                    }
                                    Err(e) => eprintln!("info string {e}"),
                                }
                            }
                        }
                        "threads" => {
                            if let Ok(v) = val.parse::<usize>() {
                                eng.threads = v.clamp(1, 64);
                                if !eng.searching {
                                    if let Some(s) = eng.searcher.as_mut() {
                                        s.threads = eng.threads;
                                    }
                                }
                            }
                        }
                        "move overhead" => {
                            if let Ok(v) = val.parse::<u64>() {
                                eng.move_overhead_ms = v.clamp(0, 1000);
                                if !eng.searching {
                                    if let Some(s) = eng.searcher.as_mut() {
                                        s.move_overhead_ms = eng.move_overhead_ms;
                                    }
                                }
                            }
                        }
                        "screluscale" => {
                            if let Ok(v) = val.parse::<i32>() {
                                crate::screlu::set_eval_scale(v);
                            }
                        }
                        "uci_chess960" => {
                            eng.chess960 = is_true;
                            eng.pos.chess960 = eng.chess960;
                        }
                        "uci_showwdl" => {
                            crate::search::SHOW_WDL
                                .store(is_true, std::sync::atomic::Ordering::Relaxed);
                        }
                        "syzygypath" => match crate::syzygy::load_paths(&val) {
                            Ok((0, 0)) => println!("info string syzygy unloaded"),
                            Ok((files, max_p)) => println!(
                                "info string syzygy loaded {} tablebase files (max {} pieces)",
                                files, max_p
                            ),
                            Err(e) => eprintln!("info string {e}"),
                        },
                        "syzygyprobedepth" => {
                            if let Ok(v) = val.parse::<i32>() {
                                crate::syzygy::set_probe_depth(v);
                            }
                        }
                        "syzygyprobelimit" => {
                            if let Ok(v) = val.parse::<u32>() {
                                crate::syzygy::set_probe_limit(v);
                            }
                        }
                        "syzygy50moverule" => {
                            crate::syzygy::set_rule50(is_true);
                        }
                        "searchparams" => {
                            let joined = val.replace(' ', ",");
                            let mut p = crate::search::SearchParams::default();
                            match p.apply_kv(&joined) {
                                Ok(()) => {
                                    eng.search_params = p;
                                    if let Some(s) = eng.searcher.as_mut() {
                                        s.params = p;
                                    }
                                    println!("info string SearchParams {}", p.to_kv_string());
                                }
                                Err(e) => eprintln!("info string SearchParams error: {e}"),
                            }
                        }
                        "chromateval" => {
                            if !is_true {
                                crate::chromatique::unload();
                                println!("info string chromatique eval unloaded");
                            } else if let Err(e) = crate::chromatique::load() {
                                eprintln!("info string chromatique load failed: {e}");
                            }
                        }
                        "evalfile" => {
                            if !val.is_empty() {
                                load_eval_path(&val);
                            }
                        }
                        "usemcts" => {
                            eng.use_mcts = is_true;
                            if let Some(s) = eng.searcher.as_mut() {
                                s.use_mcts = is_true;
                            }
                        }
                        "mctsqsearch" => {
                            eng.mcts_qsearch = is_true;
                            if let Some(s) = eng.searcher.as_mut() {
                                s.mcts_cfg.use_qsearch = is_true;
                            }
                        }
                        "mctsscout" => {
                            eng.mcts_scout = is_true;
                            if let Some(s) = eng.searcher.as_mut() {
                                s.mcts_cfg.use_scout = is_true;
                            }
                        }
                        "mctspolicydir" => match crate::mcts::load_ext_policy_dir(&val) {
                            Ok(()) => println!("info string mcts policy loaded {}", val),
                            Err(e) => eprintln!("info string mcts policy error: {e}"),
                        },
                        "mctspolicyv2file" => match crate::mcts::load_ext_policy_v2_file(&val) {
                            Ok(()) => println!("info string mcts policy v2 loaded {}", val),
                            Err(e) => eprintln!("info string mcts policy v2 error: {e}"),
                        },
                        "mctsvaluefile" => match crate::mcts_value::load_mcts_value_file(&val) {
                            Ok(()) => println!("info string mcts value net loaded {}", val),
                            Err(e) => eprintln!("info string mcts value net error: {e}"),
                        },
                        "mctscpuct" => {
                            if let Ok(v) = val.parse::<i32>() {
                                eng.mcts_cpuct = v.clamp(50, 400);
                                if let Some(s) = eng.searcher.as_mut() {
                                    s.mcts_cfg.cpuct = eng.mcts_cpuct as f32 / 100.0;
                                }
                            }
                        }
                        "mctsrootcpuct" => {
                            if let Ok(v) = val.parse::<i32>() {
                                eng.mcts_root_cpuct = v.clamp(50, 400);
                                if let Some(s) = eng.searcher.as_mut() {
                                    s.mcts_cfg.root_cpuct = eng.mcts_root_cpuct as f32 / 100.0;
                                }
                            }
                        }
                        "mctscpuctfactor" => {
                            if let Ok(v) = val.parse::<i32>() {
                                eng.mcts_cpuct_factor = v.clamp(0, 600);
                                if let Some(s) = eng.searcher.as_mut() {
                                    s.mcts_cfg.cpuct_factor = eng.mcts_cpuct_factor as f32 / 100.0;
                                }
                            }
                        }
                        "mctsfpu" => {
                            if let Ok(v) = val.parse::<i32>() {
                                eng.mcts_fpu = v.clamp(0, 80);
                                if let Some(s) = eng.searcher.as_mut() {
                                    s.mcts_cfg.fpu_reduction = eng.mcts_fpu as f32 / 100.0;
                                }
                            }
                        }
                        "mctsrootfpu" => {
                            if let Ok(v) = val.parse::<i32>() {
                                eng.mcts_root_fpu = v.clamp(0, 60);
                                if let Some(s) = eng.searcher.as_mut() {
                                    s.mcts_cfg.root_fpu_reduction = eng.mcts_root_fpu as f32 / 100.0;
                                }
                            }
                        }
                        "mctspolicytemp" => {
                            if let Ok(v) = val.parse::<i32>() {
                                eng.mcts_policy_temp = v.clamp(30, 200);
                                if let Some(s) = eng.searcher.as_mut() {
                                    s.mcts_cfg.policy_temp = eng.mcts_policy_temp as f32 / 100.0;
                                    s.mcts_cfg.root_policy_temp =
                                        (eng.mcts_policy_temp as f32 / 100.0) * 1.15;
                                }
                            }
                        }
                        "mctsdynamism" => {
                            if let Ok(v) = val.parse::<i32>() {
                                eng.mcts_dynamism = v.clamp(0, 100);
                                if let Some(s) = eng.searcher.as_mut() {
                                    s.mcts_cfg.dynamism = eng.mcts_dynamism;
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            "position" => {
                while eng.searching {
                    PONDERING.store(false, Ordering::Release);
                    STOP_REQUESTED.store(true, Ordering::Relaxed);
                    if let Ok(s) = done_rx.recv() {
                        eng.searcher = Some(s);
                    }
                    eng.searching = false;
                }
                STOP_REQUESTED.store(false, Ordering::Relaxed);
                eng.set_position(&toks);
            }
            "d" | "display" => {
                print!("{}", eng.pos.pretty());
                println!("legal: {}", eng.legal_moves_count());
            }
            "go" => {
                while eng.searching {
                    PONDERING.store(false, Ordering::Release);
                    STOP_REQUESTED.store(true, Ordering::Relaxed);
                    if let Ok(s) = done_rx.recv() {
                        eng.searcher = Some(s);
                    }
                    eng.searching = false;
                }
                STOP_REQUESTED.store(false, Ordering::Relaxed);
                if eng.hash_dirty {
                    if let Some(s) = eng.searcher.as_mut() {
                        s.resize(eng.hash_mb);
                    }
                    eng.hash_dirty = false;
                }
                if let Some(s) = eng.searcher.as_mut() {
                    s.threads = eng.threads;
                    s.multi_pv = eng.multi_pv;
                    s.move_overhead_ms = eng.move_overhead_ms;
                    s.params = eng.search_params;
                    s.use_mcts = eng.use_mcts;
                    s.mcts_cfg.use_qsearch = eng.mcts_qsearch;
                    s.mcts_cfg.use_scout = eng.mcts_scout;
                    s.mcts_cfg.cpuct = eng.mcts_cpuct as f32 / 100.0;
                    s.mcts_cfg.root_cpuct = eng.mcts_root_cpuct as f32 / 100.0;
                    s.mcts_cfg.cpuct_factor = eng.mcts_cpuct_factor as f32 / 100.0;
                    s.mcts_cfg.fpu_reduction = eng.mcts_fpu as f32 / 100.0;
                    s.mcts_cfg.root_fpu_reduction = eng.mcts_root_fpu as f32 / 100.0;
                    s.mcts_cfg.policy_temp = eng.mcts_policy_temp as f32 / 100.0;
                    s.mcts_cfg.root_policy_temp = (eng.mcts_policy_temp as f32 / 100.0) * 1.15;
                    s.mcts_cfg.dynamism = eng.mcts_dynamism;
                    s.mcts_cfg.hash_mb = eng.hash_mb;
                }
                eng.go(&toks, &done_tx);
            }
            "ponderhit" => {
                PONDERING.store(false, Ordering::Release);
            }
            "bench" => {
                while eng.searching {
                    PONDERING.store(false, Ordering::Release);
                    STOP_REQUESTED.store(true, Ordering::Relaxed);
                    if let Ok(s) = done_rx.recv() {
                        eng.searcher = Some(s);
                    }
                    eng.searching = false;
                }
                STOP_REQUESTED.store(false, Ordering::Relaxed);
                if eng.hash_dirty {
                    if let Some(s) = eng.searcher.as_mut() {
                        s.resize(eng.hash_mb);
                    }
                    eng.hash_dirty = false;
                }
                let depth = toks
                    .get(1)
                    .and_then(|s| s.parse::<u32>().ok())
                    .unwrap_or(12)
                    .clamp(1, 30);
                eng.bench(depth);
            }
            "eval" => {
                let v = crate::eval::evaluate(&mut eng.pos);
                let pieces = eng.pos.occ[2].count_ones();
                let bucket = (pieces.saturating_sub(2) / 4).min(7);
                if let Some((hl, fast_l1, scale)) = crate::screlu::loaded_info() {
                    println!(
                        "info string static eval {} cp (backend=screlu HL={} fast_l1={} scale={} bucket={} pieces={})",
                        v, hl, fast_l1, scale, bucket, pieces
                    );
                } else {
                    println!(
                        "info string static eval {} cp (bucket={} pieces={})",
                        v, bucket, pieces
                    );
                }
            }
            "nnueeval" => match crate::nnue::try_evaluate(&mut eng.pos) {
                Some(v) => println!("info string nnue {}", v),
                None => println!("info string nnue none"),
            },
            "screlueval" => match crate::screlu::try_evaluate(&mut eng.pos) {
                Some(v) => println!("info string screlu {}", v),
                None => println!("info string screlu none"),
            },
            "patriciaeval" => match crate::patricia::try_evaluate(&mut eng.pos) {
                Some(v) => println!("info string patricia {}", v),
                None => println!("info string patricia none"),
            },
            #[cfg(feature = "eval-sf18")]
            "sf18eval" => match crate::sf18::try_evaluate(&mut eng.pos) {
                Some(v) => println!("info string sf18 {}", v),
                None => println!("info string sf18 none"),
            },
            "stop" => {
                PONDERING.store(false, Ordering::Release);
                STOP_REQUESTED.store(true, Ordering::Relaxed);
            }
            "quit" => {
                PONDERING.store(false, Ordering::Release);
                STOP_REQUESTED.store(true, Ordering::Relaxed);
                break;
            }
            _ => {}
        }
        io::stdout().flush().ok();
        // Reap a finished worker without blocking on the next input line.
        if eng.searching {
            if let Ok(s) = done_rx.try_recv() {
                eng.searcher = Some(s);
                eng.searching = false;
            }
        }
    }
}
