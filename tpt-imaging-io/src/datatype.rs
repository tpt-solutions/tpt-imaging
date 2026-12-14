//! On-disk voxel data types and endian-aware encoding.

use byteorder::{BigEndian, ByteOrder, LittleEndian};
use tpt_imaging_core::Pixel;

use crate::error::{invalid, unsupported, Result};

/// The numeric type of voxels as stored in a file.
///
/// # Example
/// ```
/// use tpt_imaging_io::DataType;
/// assert_eq!(DataType::I16.size(), 2);
/// assert_eq!(DataType::from_nifti_code(DataType::I16.nifti_code()).unwrap(), DataType::I16);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DataType {
    /// Unsigned 8-bit integer.
    U8,
    /// Signed 8-bit integer.
    I8,
    /// Unsigned 16-bit integer.
    U16,
    /// Signed 16-bit integer.
    I16,
    /// Unsigned 32-bit integer.
    U32,
    /// Signed 32-bit integer.
    I32,
    /// 32-bit IEEE float.
    F32,
    /// 64-bit IEEE float.
    F64,
}

impl DataType {
    /// Bytes per voxel.
    pub fn size(self) -> usize {
        match self {
            DataType::U8 | DataType::I8 => 1,
            DataType::U16 | DataType::I16 => 2,
            DataType::U32 | DataType::I32 | DataType::F32 => 4,
            DataType::F64 => 8,
        }
    }

    /// NIfTI-1/2 `datatype` code.
    pub fn nifti_code(self) -> i16 {
        match self {
            DataType::U8 => 2,
            DataType::I16 => 4,
            DataType::I32 => 8,
            DataType::F32 => 16,
            DataType::F64 => 64,
            DataType::I8 => 256,
            DataType::U16 => 512,
            DataType::U32 => 768,
        }
    }

    /// Parses a NIfTI-1/2 `datatype` code.
    pub fn from_nifti_code(code: i16) -> Result<Self> {
        Ok(match code {
            2 => DataType::U8,
            256 => DataType::I8,
            4 => DataType::I16,
            512 => DataType::U16,
            8 => DataType::I32,
            768 => DataType::U32,
            16 => DataType::F32,
            64 => DataType::F64,
            other => return unsupported(format!("NIfTI datatype code {other}")),
        })
    }

    /// Parses an Analyze 7.5 `datatype` code (a subset of the NIfTI codes).
    pub fn from_analyze_code(code: i16) -> Result<Self> {
        Ok(match code {
            2 => DataType::U8,
            4 => DataType::I16,
            8 => DataType::I32,
            16 => DataType::F32,
            64 => DataType::F64,
            other => return unsupported(format!("Analyze datatype code {other}")),
        })
    }

    /// Analyze 7.5 code, if the type is representable there.
    pub fn analyze_code(self) -> Result<i16> {
        Ok(match self {
            DataType::U8 => 2,
            DataType::I16 => 4,
            DataType::I32 => 8,
            DataType::F32 => 16,
            DataType::F64 => 64,
            other => return unsupported(format!("{other:?} cannot be written as Analyze 7.5")),
        })
    }

    /// NRRD `type` name.
    pub fn nrrd_name(self) -> &'static str {
        match self {
            DataType::U8 => "uint8",
            DataType::I8 => "int8",
            DataType::U16 => "uint16",
            DataType::I16 => "int16",
            DataType::U32 => "uint32",
            DataType::I32 => "int32",
            DataType::F32 => "float",
            DataType::F64 => "double",
        }
    }

    /// Parses an NRRD `type` name, accepting the common aliases.
    pub fn from_nrrd_name(name: &str) -> Result<Self> {
        Ok(match name {
            "uint8" | "uchar" | "unsigned char" | "uint8_t" => DataType::U8,
            "int8" | "signed char" | "int8_t" => DataType::I8,
            "uint16" | "ushort" | "unsigned short" | "uint16_t" => DataType::U16,
            "int16" | "short" | "signed short" | "int16_t" => DataType::I16,
            "uint32" | "uint" | "unsigned int" | "uint32_t" => DataType::U32,
            "int32" | "int" | "signed int" | "int32_t" => DataType::I32,
            "float" | "float32" => DataType::F32,
            "double" | "float64" => DataType::F64,
            other => return unsupported(format!("NRRD type '{other}'")),
        })
    }
}

/// Byte order of stored voxel data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Endian {
    Little,
    Big,
}

/// Decodes `count` voxels from `bytes` into `f64`.
pub(crate) fn decode(dt: DataType, endian: Endian, bytes: &[u8], count: usize) -> Result<Vec<f64>> {
    let need = count * dt.size();
    if bytes.len() < need {
        return invalid(format!("payload has {} bytes, need {need}", bytes.len()));
    }
    Ok(match endian {
        Endian::Little => decode_with::<LittleEndian>(dt, &bytes[..need]),
        Endian::Big => decode_with::<BigEndian>(dt, &bytes[..need]),
    })
}

fn decode_with<E: ByteOrder>(dt: DataType, bytes: &[u8]) -> Vec<f64> {
    bytes
        .chunks_exact(dt.size())
        .map(|c| match dt {
            DataType::U8 => f64::from(c[0]),
            DataType::I8 => f64::from(c[0] as i8),
            DataType::U16 => f64::from(E::read_u16(c)),
            DataType::I16 => f64::from(E::read_i16(c)),
            DataType::U32 => f64::from(E::read_u32(c)),
            DataType::I32 => f64::from(E::read_i32(c)),
            DataType::F32 => f64::from(E::read_f32(c)),
            DataType::F64 => E::read_f64(c),
        })
        .collect()
}

/// Encodes voxels into bytes of type `dt`, converting through [`Pixel::from_f64`].
pub(crate) fn encode<T: Pixel>(dt: DataType, endian: Endian, values: &[T]) -> Vec<u8> {
    let mut out = vec![0u8; values.len() * dt.size()];
    match endian {
        Endian::Little => encode_with::<LittleEndian, T>(dt, values, &mut out),
        Endian::Big => encode_with::<BigEndian, T>(dt, values, &mut out),
    }
    out
}

fn encode_with<E: ByteOrder, T: Pixel>(dt: DataType, values: &[T], out: &mut [u8]) {
    for (v, c) in values.iter().zip(out.chunks_exact_mut(dt.size())) {
        let f = v.to_f64();
        match dt {
            DataType::U8 => c[0] = u8::from_f64(f),
            DataType::I8 => c[0] = i8::from_f64(f) as u8,
            DataType::U16 => E::write_u16(c, u16::from_f64(f)),
            DataType::I16 => E::write_i16(c, i16::from_f64(f)),
            DataType::U32 => E::write_u32(c, u32::from_f64(f)),
            DataType::I32 => E::write_i32(c, i32::from_f64(f)),
            DataType::F32 => E::write_f32(c, f32::from_f64(f)),
            DataType::F64 => E::write_f64(c, f),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_every_type_both_endians() {
        let values = [0.0f64, 1.0, 100.0, 7.0];
        for dt in [
            DataType::U8,
            DataType::I8,
            DataType::U16,
            DataType::I16,
            DataType::U32,
            DataType::I32,
            DataType::F32,
            DataType::F64,
        ] {
            for endian in [Endian::Little, Endian::Big] {
                let bytes = encode(dt, endian, &values);
                assert_eq!(bytes.len(), values.len() * dt.size());
                let back = decode(dt, endian, &bytes, values.len()).unwrap();
                assert_eq!(back, values, "{dt:?} {endian:?}");
            }
        }
    }

    #[test]
    fn big_endian_bytes_are_big_endian() {
        let bytes = encode(DataType::U16, Endian::Big, &[0x0102u16]);
        assert_eq!(bytes, vec![0x01, 0x02]);
    }

    #[test]
    fn short_payload_is_rejected() {
        assert!(decode(DataType::F32, Endian::Little, &[0; 3], 1).is_err());
    }

    #[test]
    fn nrrd_names_round_trip() {
        for dt in [DataType::U8, DataType::I16, DataType::F64] {
            assert_eq!(DataType::from_nrrd_name(dt.nrrd_name()).unwrap(), dt);
        }
        assert!(DataType::from_nrrd_name("complex").is_err());
    }
}
