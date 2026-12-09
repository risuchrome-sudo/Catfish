use catfish::board::Position;
use catfish::sfnet::SfNet;
use std::io::{BufRead, Write};

fn main() {
    let mut args = std::env::args().skip(1);
    let net = args.next().expect("usage: sfeval <net> <fens>");
    let fens = args.next().expect("usage: sfeval <net> <fens>");
    catfish::bitboard::init();
    let net = SfNet::load(&net).expect("load net");
    let file = std::fs::File::open(&fens).expect("open fens");
    let mut out = std::io::stdout();
    for line in std::io::BufReader::new(file).lines() {
        let line = line.unwrap();
        let fen = line.trim();
        if fen.is_empty() {
            continue;
        }
        match Position::from_fen(fen) {
            Some(pos) => {
                let v = net.eval(&pos);
                let s = net.scale(v, &pos);
                writeln!(out, "{v}\t{s}\t{fen}").unwrap();
            }
            None => writeln!(out, "ERR\tERR\t{fen}").unwrap(),
        }
    }
}
