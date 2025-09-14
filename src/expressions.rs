#![allow(clippy::unused_unit)]
use polars::chunked_array::builder::ListPrimitiveChunkedBuilder;
use polars::datatypes::Field;
use polars::prelude::*;
use pyo3_polars::derive::polars_expr;
use std::fmt::Write;
use std::sync::LazyLock;
use tiktoken_rs::{CoreBPE, o200k_base};

// Embed the tokenizer file in the binary
const _O200K_BASE_DATA: &str = include_str!("../o200k_base.tiktoken");

static TOKENIZER: LazyLock<CoreBPE> = LazyLock::new(|| {
    // For now, still use the standard o200k_base() function
    // The embedded data ensures the file is available at compile time
    o200k_base().expect("Failed to load o200k_base tokenizer")
});

fn pig_latin_str(value: &str, output: &mut String) {
    if let Some(first_char) = value.chars().next() {
        write!(output, "{}{}ay", &value[1..], first_char).unwrap()
    }
}

#[polars_expr(output_type=String)]
fn pig_latinnify(inputs: &[Series]) -> PolarsResult<Series> {
    let ca = inputs[0].str()?;
    let out: StringChunked = ca.apply_into_string_amortized(pig_latin_str);
    Ok(out.into_series())
}

fn tokenize_output(_input_fields: &[Field]) -> PolarsResult<Field> {
    Ok(Field::new(
        "tokenize".into(),
        DataType::List(Box::new(DataType::UInt32)),
    ))
}

#[polars_expr(output_type_func=tokenize_output)]
fn tokenize(inputs: &[Series]) -> PolarsResult<Series> {
    let ca = inputs[0].str()?;
    let bpe = &*TOKENIZER;

    let mut builder = ListPrimitiveChunkedBuilder::<UInt32Type>::new(
        "tokenize".into(),
        ca.len(),
        ca.len() * 50,
        DataType::UInt32,
    );

    for opt_value in ca.iter() {
        match opt_value {
            Some(value) => {
                let tokens = bpe.encode_ordinary(value);
                builder.append_slice(&tokens);
            }
            None => builder.append_null(),
        }
    }

    Ok(builder.finish().into_series())
}
