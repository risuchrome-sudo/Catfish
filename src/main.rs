use catfish::uci::Uci;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(|s| s.as_str()) == Some("datagen") {
        catfish::datagen::run(&args[1..]);
        return;
    }
    let mut uci = Uci::new();
    uci.run();
}
