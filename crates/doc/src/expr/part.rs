//! An expression worked out for its unit alone, whatever its names stand for: the same grammar and the
//! same functions as [`super::Value`], with names that have a unit and no value.

use super::{Defaults, Dims, FUNCTIONS, Number, Value, add, call, modulo, mul, pow};
use crate::DocError;

type Result<T> = std::result::Result<T, DocError>;

/// A part of an expression: its unit, and its value where no name has a say in it.
#[derive(Clone, Copy, Debug)]
pub(super) struct Part {
    dims: Dims,
    known: Option<f64>,
}

impl From<Value> for Part {
    fn from(v: Value) -> Self {
        Part { dims: v.dims(), known: Some(v.v) }
    }
}

impl Part {
    /// What a name stands for: anything in the unit of `v`.
    pub(super) fn named(v: Value) -> Self {
        Self::of(v.dims())
    }

    /// A 1 in its unit, or the 0 it always is, which is 0 in every unit.
    pub(super) fn unit(self) -> Value {
        Value::with_dims(if self.known == Some(0.0) { 0.0 } else { 1.0 }, self.dims)
    }

    fn of(dims: Dims) -> Self {
        Part { dims, known: None }
    }

    fn value(self) -> Option<Value> {
        self.known.map(|v| Value::with_dims(v, self.dims))
    }

    /// The unit that all of `parts` are read in, which go together only in one. A plain number among
    /// them counts whatever it is beside (`min(0, n, w)`), but for a 0.
    fn common(parts: &[Self], d: Defaults) -> Result<Dims> {
        let dims = parts.iter().map(|p| p.dims).find(|dims| *dims != [0; 3]).unwrap_or_default();
        for part in parts {
            add(Value::with_dims(1.0, dims), part.unit(), false, d)?;
        }
        Ok(dims)
    }
}

impl Number for Part {
    fn dims(&self) -> Dims {
        self.dims
    }

    fn neg(self) -> Self {
        Part { known: self.known.map(|v| -v), ..self }
    }

    fn plus_inches(self, inches: Self) -> Self {
        Part { known: self.known.zip(inches.known).map(|(feet, inches)| feet + inches), ..self }
    }

    fn add(self, b: Self, sub: bool, d: Defaults) -> Result<Self> {
        match (self.value(), b.value()) {
            (Some(a), Some(b)) => Ok(add(a, b, sub, d)?.into()),
            _ => Self::common(&[self, b], d).map(Self::of),
        }
    }

    fn mul(self, b: Self, div: bool) -> Result<Self> {
        if let (Some(a), Some(b)) = (self.value(), b.value()) {
            return Ok(mul(a, b, div)?.into());
        }
        let product = mul(self.unit(), b.unit(), div)?;
        // 0 times anything is 0.
        Ok(if product.v == 0.0 { product.into() } else { Self::of(product.dims()) })
    }

    fn modulo(self, b: Self, d: Defaults) -> Result<Self> {
        match (self.value(), b.value()) {
            (Some(a), Some(b)) => Ok(modulo(a, b, d)?.into()),
            _ => Self::common(&[self, b], d).map(Self::of),
        }
    }

    fn pow(self, e: Self) -> Result<Self> {
        if let (Some(a), Some(b)) = (self.value(), e.value()) {
            return Ok(pow(a, b)?.into());
        }
        // With an exponent that changes, so would the unit: of a half, `pow` refuses any but none.
        let e = e.value().unwrap_or(Value::with_dims(0.5, e.dims));
        Ok(Self::of(pow(Value::with_dims(1.0, self.dims), e)?.dims()))
    }

    fn call(f: &str, args: &[Self], d: Defaults) -> Result<Self> {
        if let Some(known) = args.iter().map(|a| a.value()).collect::<Option<Vec<_>>>() {
            return Ok(call(f, &known, d)?.into());
        }
        match (f, args) {
            ("pow", [a, b]) => return a.pow(*b),
            ("mod", [a, b]) => return a.modulo(*b, d),
            ("if", [_, branches @ ..]) => drop(Self::common(branches, d)?),
            (_, [_, _, ..]) => drop(Self::common(args, d)?),
            _ => {}
        }
        // What `f` gives for a 1 in the unit of each, which every function but `atanh` takes.
        let ones = args.iter().map(|a| if f == "atanh" { Value { v: 0.0, ..a.unit() } } else { a.unit() });
        Ok(Self::of(call(f, &ones.collect::<Vec<_>>(), d)?.dims()))
    }
}

/// An expression read for its grammar and its names, with nothing in it worked out.
#[derive(Clone, Copy)]
pub(super) struct Grammar;

impl From<Value> for Grammar {
    fn from(_: Value) -> Self {
        Grammar
    }
}

impl Number for Grammar {
    fn dims(&self) -> Dims {
        [0; 3]
    }
    fn neg(self) -> Self {
        self
    }
    fn plus_inches(self, _: Self) -> Self {
        self
    }
    fn add(self, _: Self, _: bool, _: Defaults) -> Result<Self> {
        Ok(self)
    }
    fn mul(self, _: Self, _: bool) -> Result<Self> {
        Ok(self)
    }
    fn modulo(self, _: Self, _: Defaults) -> Result<Self> {
        Ok(self)
    }
    fn pow(self, _: Self) -> Result<Self> {
        Ok(self)
    }
    fn call(f: &str, _: &[Self], _: Defaults) -> Result<Self> {
        if FUNCTIONS.iter().any(|(name, _)| *name == f) { Ok(Grammar) } else { Err(DocError::Expr(format!("unknown function `{f}`"))) }
    }
}
