#[test]
fn index_dump() {
    let b=BOUNDARY.as_ref().unwrap_or_else(|_|std::process::abort());
    let mut out=Vec::<u8>::new();
    for v in &b.tile_states {out.extend_from_slice(&v.to_le_bytes());}
    for t in &b.mixed_tiles {out.extend_from_slice(&t.count.to_le_bytes());out.extend_from_slice(&t.first.to_le_bytes());}
    for p in &b.parts {out.extend_from_slice(&p.first.to_le_bytes());out.extend_from_slice(&p.count.to_le_bytes());out.extend_from_slice(&p.bytes.to_le_bytes());}
    for t in b.sampler_tiles.iter() {out.extend_from_slice(t);}
    let mut cache=BoundaryCache::default();
    for i in 0_u64..524288 {
        let word=(((i*8+3) & 0x3fffff)<<42)|match i%4 {0=>0,1=>(1_u64<<42)-1,_=>i.wrapping_mul(0xd6e8feb86659fd93)&((1_u64<<42)-1)};
        let st=SampleState::try_from((word,&mut cache)).unwrap_or_else(|_|std::process::abort());
        out.push(u8::from(st.is_complete()));
        if let Some(p)=st.point {
            out.extend_from_slice(&p.latitude.to_le_bytes());
            out.extend_from_slice(&p.longitude.to_le_bytes());
        }
    }
    assert!(std::fs::write("index.dump",out).is_ok());
}
