//! The arrays of the input and output files: .npz (numpy's savez) and the
//! plain-text form.

use crate::*;

pub(crate) struct Array {
    pub(crate) shape: Vec<usize>,
    pub(crate) data: Vec<Real>,
}

/// Plain-text arrays: a header line "name dim1 dim2 ..." (just "name" for a
/// scalar), then the values. One pass finds the headers; the arrays' bodies
/// are then cut at line breaks into pieces of about 64 KB, parsed on separate
/// threads with std's exactly rounded parse, and joined in order.
pub(crate) fn load_text(path: &str) -> HashMap<String, Array> {
    let text = fs::read_to_string(path).unwrap_or_else(|e| fail(&format!("{path}: {e}")));
    let mut sections: Vec<(String, Vec<usize>, usize, usize)> = Vec::new(); // name, shape, body start, body end
    let mut at = 0;
    for line in text.split_inclusive('\n') {
        let mut words = line.split_whitespace();
        if let Some(first) = words.next() {
            if first.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_') {
                if let Some(last) = sections.last_mut() {
                    last.3 = at;
                }
                let shape = words.map(|d| d.parse().expect("bad dimension")).collect();
                sections.push((first.to_string(), shape, at + line.len(), text.len()));
            }
        }
        at += line.len();
    }
    const PIECE: usize = 1 << 16;
    let mut pieces: Vec<(usize, &str)> = Vec::new(); // (section, text)
    for (k, &(_, _, start, end)) in sections.iter().enumerate() {
        let mut from = start;
        while from < end {
            let to = if end - from <= PIECE {
                end
            } else {
                from + PIECE + text[from + PIECE..end].find('\n').map_or(end - from - PIECE, |i| i + 1)
            };
            pieces.push((k, &text[from..to]));
            from = to;
        }
    }
    let parsed: Vec<Vec<Real>> = thread::scope(|scope| {
        let handles: Vec<_> = pieces.iter().map(|&(_, piece)| scope.spawn(move || {
            piece.split_ascii_whitespace().map(|v| v.parse::<Real>().expect("bad number")).collect::<Vec<Real>>()
        })).collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut arrays: HashMap<String, Array> = HashMap::new();
    for (name, shape, _, _) in &sections {
        arrays.insert(name.clone(), Array { shape: shape.clone(), data: Vec::new() });
    }
    for (&(k, _), values) in pieces.iter().zip(parsed) {
        arrays.get_mut(&sections[k].0).unwrap().data.extend(values);
    }
    arrays
}

/// The arrays of an input file: .npz (numpy's savez), or the plain-text form.
pub(crate) fn load(path: &str) -> HashMap<String, Array> {
    if path.ends_with(".npz") { load_npz(path) } else { load_text(path) }
}

/// The arrays of an .npz file: numpy's savez writes a zip archive of
/// uncompressed .npy files, so reading it is finding each file through the
/// zip's central directory and copying its values, where the text form
/// needs ~70,000 numbers parsed (the idea is from brianting's and
/// pan-jia-cheng's entries). Float64 values are rounded to Real once.
pub(crate) fn load_npz(path: &str) -> HashMap<String, Array> {
    let bytes = fs::read(path).unwrap_or_else(|e| fail(&format!("{path}: {e}")));
    let bad = |what: &str| -> ! { fail(&format!("{path}: {what}")) };
    let field = |at: usize, len: usize| -> u64 {
        let b = bytes.get(at..at + len).unwrap_or_else(|| bad("truncated"));
        b.iter().rev().fold(0, |v, &x| v << 8 | x as u64)
    };
    // The end of central directory record, then the zip64 one if the counts overflowed.
    let end = (0..bytes.len().saturating_sub(21)).rev()
        .find(|&i| bytes[i..i + 4] == [0x50, 0x4b, 5, 6]).unwrap_or_else(|| bad("not a zip file"));
    let (mut count, mut directory) = (field(end + 10, 2), field(end + 16, 4));
    if count == 0xffff || directory == 0xffff_ffff {
        let zip64 = field(end - 12, 8) as usize; // from the zip64 locator just before
        (count, directory) = (field(zip64 + 32, 8), field(zip64 + 48, 8));
    }
    let mut arrays = HashMap::new();
    let mut at = directory as usize;
    for _ in 0..count {
        if field(at, 4) != 0x0201_4b50 {
            bad("bad central directory");
        }
        let (method, names, extras, comments) = (field(at + 10, 2), field(at + 28, 2) as usize, field(at + 30, 2) as usize, field(at + 32, 2) as usize);
        let (mut size, mut local) = (field(at + 20, 4), field(at + 42, 4));
        // Sizes and offsets that do not fit in 32 bits are in the zip64 extra field.
        let mut extra = at + 46 + names;
        while extra + 4 <= at + 46 + names + extras {
            let (tag, len) = (field(extra, 2), field(extra + 2, 2) as usize);
            if tag == 1 {
                let mut next = extra + 4;
                for value in [None, Some(&mut size), Some(&mut local)] {
                    let wanted = match &value { None => field(at + 24, 4) == 0xffff_ffff, Some(v) => **v == 0xffff_ffff };
                    if wanted {
                        if let Some(v) = value {
                            *v = field(next, 8);
                        }
                        next += 8;
                    }
                }
            }
            extra += 4 + len;
        }
        if method != 0 {
            bad("compressed entries are not supported (np.savez writes none)");
        }
        let name = String::from_utf8_lossy(&bytes[at + 46..at + 46 + names]).trim_end_matches(".npy").to_string();
        let local = local as usize;
        let data = local + 30 + field(local + 26, 2) as usize + field(local + 28, 2) as usize;
        let npy = bytes.get(data..data + size as usize).unwrap_or_else(|| bad("truncated entry"));
        arrays.insert(name, parse_npy(npy).unwrap_or_else(|what| bad(what)));
        at += 46 + names + extras + comments;
    }
    arrays
}

/// One .npy file: a little-endian, C-ordered array of float64, float32,
/// int64, int32 or bool.
fn parse_npy(npy: &[u8]) -> Result<Array, &'static str> {
    if npy.len() < 10 || &npy[..6] != b"\x93NUMPY" {
        return Err("not an .npy file");
    }
    let (start, len) = if npy[6] == 1 { (10, u16::from_le_bytes([npy[8], npy[9]]) as usize) } else { (12, u32::from_le_bytes([npy[8], npy[9], npy[10], npy[11]]) as usize) };
    let header = std::str::from_utf8(npy.get(start..start + len).ok_or("truncated .npy header")?).map_err(|_| "bad .npy header")?;
    let after = |key: &str| header.split(key).nth(1).ok_or("incomplete .npy header");
    if after("'fortran_order':")?.trim_start().starts_with("True") {
        return Err("Fortran-ordered arrays are not supported");
    }
    let descr = after("'descr':")?.trim_start().trim_start_matches('\'').split('\'').next().unwrap_or("");
    let dims = after("'shape':")?.trim_start().trim_start_matches('(').split(')').next().unwrap_or("");
    let shape: Vec<usize> = dims.split(',').map(str::trim).filter(|d| !d.is_empty())
        .map(|d| d.parse().map_err(|_| "bad .npy shape")).collect::<Result<_, _>>()?;
    let body = &npy[start + len..];
    let values = |size: usize| body.chunks_exact(size).take(shape.iter().product());
    let data: Vec<Real> = match descr {
        "<f8" => values(8).map(|b| f64::from_le_bytes(b.try_into().unwrap()) as Real).collect(),
        "<f4" => values(4).map(|b| f32::from_le_bytes(b.try_into().unwrap()) as Real).collect(),
        "<i8" => values(8).map(|b| i64::from_le_bytes(b.try_into().unwrap()) as Real).collect(),
        "<i4" => values(4).map(|b| i32::from_le_bytes(b.try_into().unwrap()) as Real).collect(),
        "|b1" => values(1).map(|b| b[0] as Real).collect(),
        _ => return Err("unsupported .npy dtype"),
    };
    if data.len() != shape.iter().product::<usize>() {
        return Err("truncated .npy data");
    }
    Ok(Array { shape, data })
}

/// Append one array in the same format; `integer` writes whole numbers.
pub(crate) fn save_array(out: &mut String, name: &str, shape: &[usize], values: &[Real], integer: bool) {
    out.push_str(name);
    for d in shape {
        write!(out, " {d}").unwrap();
    }
    out.push('\n');
    let width = shape.last().copied().unwrap_or(1);
    for (i, v) in values.iter().enumerate() {
        if integer {
            write!(out, "{}", *v as i64).unwrap();
        } else {
            write!(out, "{v:?}").unwrap(); // shortest form that reads back to the same double
        }
        out.push(if (i + 1) % width == 0 { '\n' } else { ' ' });
    }
}
