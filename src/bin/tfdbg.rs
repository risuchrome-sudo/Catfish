use catfish::board::Position;
use catfish::sfnet::SfNet;

fn main() {
    let mut args = std::env::args().skip(1);
    let net = args.next().expect("usage: tfdbg <net> <fen>");
    let fen = args.next().expect("usage: tfdbg <net> <fen>");
    catfish::bitboard::init();
    let net = SfNet::load(&net).expect("load net");
    let pos = Position::from_fen(&fen).expect("fen");
    let (bucket, tf) = net.debug_transform(&pos);
    println!("bucket={} tf:{}", bucket, tf[..16].iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" "));
    let (fc0, fc1, fc2, skip) = net.debug_head(&pos);
    println!("fc0:{} fc1:{} fc2:{} skip:{}", fc0[..4].iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" "), fc1[..4].iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" "), fc2, skip);
    println!("eval={}", net.eval(&pos));
}
