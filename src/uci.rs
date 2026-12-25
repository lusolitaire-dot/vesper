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

    fn parse_go(toks: &[&str]) -> Limits {
        let mut l = Limits::default();
        let mut i = 1;
        while i < toks.len() {
            let num = |t: usize| -> Option<i64> { toks.get(t).and_then(|s| s.parse().ok()) };
            match toks[i] {
                "depth" => l.depth = num(i + 1).map(|v| v as u32),
                "nodes" => l.nodes = num(i + 1).map(|v| v as u64),
                "movetime" => l.movetime = num(i + 1).map(|v| v as u64),
                "wtime" => l.wtime = num(i + 1),
                "btime" => l.btime = num(i + 1),
                "winc" => l.winc = num(i + 1),
                "binc" => l.binc = num(i + 1),
                "movestogo" => l.movestogo = num(i + 1).map(|v| v.max(1) as u32),
                "infinite" => l.infinite = true,
                "ponder" => l.ponder = true,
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

        let limits = Self::parse_go(toks);
        // Consult Polyglot opening book in played games (skip in analysis / ponder / MultiPV).
        if self.own_book
            && !limits.infinite
            && !limits.ponder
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
                if let Some(pm) = searcher.best_ponder_move() {
                    println!(
                        "bestmove {} ponder {}",
                        pos.format_uci_move(mv),
                        pos.format_uci_move(pm)
                    );
                } else {
                    println!("bestmove {}", pos.format_uci_move(mv));
                }
                io::stdout().flush().ok();
                let _ = tx.send(searcher);
            })
            .expect("spawn search thread");
    }

    fn bench(&mut self) {
        const FENS: [&str; 6] = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        ];
        let searcher = self.searcher.as_mut().expect("searcher missing");
        let start = std::time::Instant::now();
        let mut total = 0u64;
        for fen in FENS {
            self.pos = Position::from_fen(fen);
            let limits = Limits {
                depth: Some(13),
                ..Default::default()
            };
            let _ = searcher.search(&mut self.pos, limits);
            total += searcher.nodes;
        }
        let el = start.elapsed().as_secs_f64();
        println!(
            "bench nodes {} time {:.3}s nps {:.0}",
            total,
            el,
            total as f64 / el.max(1e-9)
        );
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
        crate::patricia::unload();
        #[cfg(feature = "eval-sf18")]
        crate::sf18::unload();
        println!("info string nnue unloaded");
        return;
    }
    if std::path::Path::new(path).is_dir() {
        crate::nnue::unload();
        crate::screlu::unload();
        #[cfg(feature = "eval-sf18")]
        crate::sf18::unload();
        match crate::patricia::load_dir(path) {
            Ok(()) => println!("info string patricia loaded {}", path),
            Err(e) => eprintln!("info string {e}"),
        }
        return;
    }

    if let Ok(meta) = std::fs::metadata(path) {
        if crate::screlu::is_screlu_size(meta.len()) {
            crate::patricia::unload();
            crate::nnue::unload();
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

pub fn run_bench() {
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
    eng.bench();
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
                println!("id name Vesper 1.1");
                println!("id author lusolitaire-dot & Antigravity");
                println!("option name Hash type spin default 16 min 1 max 2048");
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
                println!("option name SearchParams type string default <defaults>");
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
                if let Some(s) = eng.searcher.as_mut() {
                    s.new_game();
                }
            }
            "setoption" => {
                if toks.len() >= 5 && toks[1] == "name" && toks[2] == "Hash" && toks[3] == "value" {
                    if let Ok(v) = toks[4].parse::<usize>() {
                        let clamped = v.clamp(1, 2048);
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
                } else if toks.len() >= 4
                    && toks[1] == "name"
                    && toks[2] == "Clear"
                    && toks[3] == "Hash"
                {
                    if !eng.searching {
                        if let Some(s) = eng.searcher.as_mut() {
                            s.new_game();
                        }
                    }
                } else if toks.len() >= 5
                    && toks[1] == "name"
                    && toks[2] == "MultiPV"
                    && toks[3] == "value"
                {
                    if let Ok(v) = toks[4].parse::<usize>() {
                        eng.multi_pv = v.clamp(1, 64);
                        if !eng.searching {
                            if let Some(s) = eng.searcher.as_mut() {
                                s.multi_pv = eng.multi_pv;
                            }
                        }
                    }
                } else if toks.len() >= 5
                    && toks[1] == "name"
                    && toks[2] == "Ponder"
                    && toks[3] == "value"
                {
                    // Ponder is activated per-search via `go ponder` + `ponderhit`.
                } else if toks.len() >= 5
                    && toks[1] == "name"
                    && toks[2] == "OwnBook"
                    && toks[3] == "value"
                {
                    eng.own_book = toks[4] == "true";
                } else if toks.len() >= 5
                    && toks[1] == "name"
                    && toks[2] == "BookBestMove"
                    && toks[3] == "value"
                {
                    eng.book_best_move = toks[4] == "true";
                } else if toks.len() >= 5
                    && toks[1] == "name"
                    && toks[2] == "BookDepth"
                    && toks[3] == "value"
                {
                    if let Ok(v) = toks[4].parse::<u16>() {
                        eng.book_depth = v.clamp(1, 100);
                    }
                } else if toks.len() >= 5
                    && toks[1] == "name"
                    && toks[2] == "BookFile"
                    && toks[3] == "value"
                {
                    let path = toks[4..].join(" ");
                    if path.is_empty() || path == "<empty>" || path == "none" {
                        eng.book = None;
                        println!("info string book unloaded");
                    } else {
                        match crate::book::PolyglotBook::load(&path) {
                            Ok(bk) => {
                                println!("info string book loaded {} ({} entries)", path, bk.len());
                                eng.book = Some(bk);
                            }
                            Err(e) => eprintln!("info string {e}"),
                        }
                    }
                } else if toks.len() >= 5
                    && toks[1] == "name"
                    && toks[2] == "Threads"
                    && toks[3] == "value"
                {
                    if let Ok(v) = toks[4].parse::<usize>() {
                        eng.threads = v.clamp(1, 64);
                        if !eng.searching {
                            if let Some(s) = eng.searcher.as_mut() {
                                s.threads = eng.threads;
                            }
                        }
                    }
                } else if toks.len() >= 6
                    && toks[1] == "name"
                    && toks[2] == "Move"
                    && toks[3] == "Overhead"
                    && toks[4] == "value"
                {
                    if let Ok(v) = toks[5].parse::<u64>() {
                        eng.move_overhead_ms = v.clamp(0, 1000);
                        if !eng.searching {
                            if let Some(s) = eng.searcher.as_mut() {
                                s.move_overhead_ms = eng.move_overhead_ms;
                            }
                        }
                    }
                } else if toks.len() >= 5
                    && toks[1] == "name" && toks[2] == "ScreluScale" && toks[3] == "value"
                {
                    if let Ok(v) = toks[4].parse::<i32>() {
                        crate::screlu::set_eval_scale(v);
                    }
                } else if toks.len() >= 5
                    && toks[1] == "name"
                    && toks[2] == "UCI_Chess960"
                    && toks[3] == "value"
                {
                    eng.chess960 = toks[4] == "true";
                    eng.pos.chess960 = eng.chess960;
                } else if toks.len() >= 5
                    && toks[1] == "name" && toks[2] == "UCI_ShowWDL" && toks[3] == "value"
                {
                    crate::search::SHOW_WDL
                        .store(toks[4] == "true", std::sync::atomic::Ordering::Relaxed);
                } else if toks.len() >= 5
                    && toks[1] == "name" && toks[2] == "SearchParams" && toks[3] == "value"
                {
                    // Value may contain commas in one token (UCI string values
                    // are not split on spaces by our tokenizer beyond toks[4];
                    // join the remainder defensively).
                    let joined = toks[4..].join(",");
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
                } else if toks.len() >= 5
                    && toks[1] == "name" && toks[2] == "ChromatEval" && toks[3] == "value"
                {
                    if toks[4] != "true" {
                        crate::chromatique::unload();
                        println!("info string chromatique eval unloaded");
                    } else if let Err(e) = crate::chromatique::load() {
                        eprintln!("info string chromatique load failed: {e}");
                    }
                } else if toks.len() >= 5
                    && toks[1] == "name"
                    && toks[2] == "EvalFile"
                    && toks[3] == "value"
                {
                    let path = toks[4..].join(" ");
                    load_eval_path(&path);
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
                eng.bench();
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
