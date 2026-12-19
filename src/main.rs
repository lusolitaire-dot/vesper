fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("tune") {
        tempest::tune::run(&args[2..]);
    } else {
        tempest::uci::run();
    }
}
