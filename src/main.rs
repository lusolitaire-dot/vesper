fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("tune") => tempest::tune::run(&args[2..]),
        Some("bench") => tempest::uci::run_bench(),
        _ => tempest::uci::run(),
    }
}
