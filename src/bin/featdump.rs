use catfish::board::Position;
use catfish::sfnet::SfNet;

fn main() {
    let mut args = std::env::args().skip(1);
    let net = args.next().expect("usage: featdump <net> <fen>");
    let fen = args.next().expect("usage: featdump <net> <fen>");
    catfish::bitboard::init();
    let net = SfNet::load(&net).expect("load net");
    let pos = Position::from_fen(&fen).expect("fen");
    for p in 0..2u8 {
        let (psq, thr, pp) = net.debug_features(&pos, p);
        println!("P{} K32 {}:{}", p, psq.len(), psq.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" "));
        println!("P{} THR {}:{}", p, thr.len(), thr.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" "));
        println!("P{} PP {}:{}", p, pp.len(), pp.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" "));
    }
}
