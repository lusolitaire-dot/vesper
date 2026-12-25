fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("tune") => tempest::tune::run(&args[2..]),
        Some("bench") => {
            let depth = args.get(2).and_then(|s| s.parse::<u32>().ok());
            tempest::uci::run_bench(depth);
        }
        _ => tempest::uci::run(),
    }
}
