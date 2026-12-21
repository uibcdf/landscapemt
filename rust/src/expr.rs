//! Bytecode expression compiler and reverse-mode automatic differentiation.
//!
//! Compiles an analytical formula string once into a flat SSA tape (`Vec<Op>`),
//! then evaluates energy and exact analytical gradient with zero heap allocation
//! for standard expressions (<= 128 tape ops).

use std::collections::HashMap;

#[derive(Clone, Copy, Debug)]
enum Op {
    Var(usize),
    Const(f64),
    Neg(usize),
    Add(usize, usize),
    Sub(usize, usize),
    Mul(usize, usize),
    Div(usize, usize),
    PowInt(usize, i32),
    Pow(usize, usize),
    Sin(usize),
    Cos(usize),
    Tan(usize),
    Exp(usize),
    Ln(usize),
    Sqrt(usize),
    Abs(usize),
    Sinh(usize),
    Cosh(usize),
    Tanh(usize),
    Atan(usize),
    MinImage(usize, usize),
}

#[derive(Clone, Debug)]
pub struct CompiledExpression {
    dim: usize,
    ops: Vec<Op>,
}

const STACK_CAPACITY: usize = 128;

impl CompiledExpression {
    pub fn compile(
        expression: &str,
        variables: &[String],
        parameters: &HashMap<String, f64>,
    ) -> Result<Self, String> {
        if variables.is_empty() {
            return Err("CustomPotential requires at least one variable".to_string());
        }
        let mut var_map = HashMap::with_capacity(variables.len());
        for (idx, name) in variables.iter().enumerate() {
            if name.is_empty() {
                return Err("variable names must be non-empty".to_string());
            }
            if var_map.insert(name.clone(), idx).is_some() {
                return Err(format!("duplicate variable name '{name}'"));
            }
        }
        for (name, &val) in parameters {
            if !val.is_finite() {
                return Err(format!("parameter '{name}' must be finite, got {val}"));
            }
            if var_map.contains_key(name) {
                return Err(format!(
                    "parameter '{name}' conflicts with coordinate variable name"
                ));
            }
        }

        let tokens = tokenize(expression)?;
        if tokens.is_empty() {
            return Err("expression cannot be empty".to_string());
        }

        let mut parser = Parser {
            tokens: &tokens,
            pos: 0,
            var_map: &var_map,
            parameters,
            ops: Vec::new(),
        };
        let root = parser.parse_expr()?;
        if parser.pos != tokens.len() {
            return Err(format!(
                "unexpected trailing token {:?} in expression",
                tokens[parser.pos]
            ));
        }
        debug_assert_eq!(root + 1, parser.ops.len());
        Ok(Self {
            dim: variables.len(),
            ops: parser.ops,
        })
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Evaluate energy and accumulate `grad U(x)` into `grad`.
    #[inline]
    pub fn accumulate_energy_and_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let n = self.ops.len();
        if n <= STACK_CAPACITY {
            let mut vals = [0.0; STACK_CAPACITY];
            let mut adjs = [0.0; STACK_CAPACITY];
            self.eval_with_buffers(x, grad, &mut vals[..n], &mut adjs[..n])
        } else {
            let mut vals = vec![0.0; n];
            let mut adjs = vec![0.0; n];
            self.eval_with_buffers(x, grad, &mut vals, &mut adjs)
        }
    }

    #[inline]
    fn eval_with_buffers(&self, x: &[f64], grad: &mut [f64], vals: &mut [f64], adjs: &mut [f64]) -> f64 {
        // Forward pass
        for (i, &op) in self.ops.iter().enumerate() {
            vals[i] = match op {
                Op::Var(axis) => x[axis],
                Op::Const(c) => c,
                Op::Neg(a) => -vals[a],
                Op::Add(a, b) => vals[a] + vals[b],
                Op::Sub(a, b) => vals[a] - vals[b],
                Op::Mul(a, b) => vals[a] * vals[b],
                Op::Div(a, b) => vals[a] / vals[b],
                Op::PowInt(a, p) => vals[a].powi(p),
                Op::Pow(a, b) => vals[a].powf(vals[b]),
                Op::Sin(a) => vals[a].sin(),
                Op::Cos(a) => vals[a].cos(),
                Op::Tan(a) => vals[a].tan(),
                Op::Exp(a) => vals[a].exp(),
                Op::Ln(a) => vals[a].ln(),
                Op::Sqrt(a) => vals[a].sqrt(),
                Op::Abs(a) => vals[a].abs(),
                Op::Sinh(a) => vals[a].sinh(),
                Op::Cosh(a) => vals[a].cosh(),
                Op::Tanh(a) => vals[a].tanh(),
                Op::Atan(a) => vals[a].atan(),
                Op::MinImage(a, b) => {
                    let u = vals[a];
                    let len = vals[b];
                    u - len * (u / len).round()
                }
            };
        }

        let n = self.ops.len();
        let energy = vals[n - 1];

        // Reverse pass (exact reverse-mode AD)
        adjs[n - 1] = 1.0;
        for i in (0..n).rev() {
            let adj = adjs[i];
            if adj == 0.0 {
                continue;
            }
            match self.ops[i] {
                Op::Var(axis) => {
                    grad[axis] += adj;
                }
                Op::Const(_) => {}
                Op::Neg(a) => {
                    adjs[a] -= adj;
                }
                Op::Add(a, b) => {
                    adjs[a] += adj;
                    adjs[b] += adj;
                }
                Op::Sub(a, b) => {
                    adjs[a] += adj;
                    adjs[b] -= adj;
                }
                Op::Mul(a, b) => {
                    adjs[a] += adj * vals[b];
                    adjs[b] += adj * vals[a];
                }
                Op::Div(a, b) => {
                    let vb = vals[b];
                    adjs[a] += adj / vb;
                    adjs[b] -= adj * vals[a] / (vb * vb);
                }
                Op::PowInt(a, p) => {
                    if p != 0 {
                        adjs[a] += adj * (p as f64) * vals[a].powi(p - 1);
                    }
                }
                Op::Pow(a, b) => {
                    let va = vals[a];
                    let vb = vals[b];
                    if vb != 0.0 {
                        adjs[a] += adj * vb * va.powf(vb - 1.0);
                    }
                    if va > 0.0 {
                        adjs[b] += adj * vals[i] * va.ln();
                    }
                }
                Op::Sin(a) => {
                    adjs[a] += adj * vals[a].cos();
                }
                Op::Cos(a) => {
                    adjs[a] -= adj * vals[a].sin();
                }
                Op::Tan(a) => {
                    let c = vals[a].cos();
                    adjs[a] += adj / (c * c);
                }
                Op::Exp(a) => {
                    adjs[a] += adj * vals[i];
                }
                Op::Ln(a) => {
                    adjs[a] += adj / vals[a];
                }
                Op::Sqrt(a) => {
                    adjs[a] += adj / (2.0 * vals[i]);
                }
                Op::Abs(a) => {
                    let va = vals[a];
                    let s = if va > 0.0 {
                        1.0
                    } else if va < 0.0 {
                        -1.0
                    } else {
                        0.0
                    };
                    adjs[a] += adj * s;
                }
                Op::Sinh(a) => {
                    adjs[a] += adj * vals[a].cosh();
                }
                Op::Cosh(a) => {
                    adjs[a] += adj * vals[a].sinh();
                }
                Op::Tanh(a) => {
                    let t = vals[i];
                    adjs[a] += adj * (1.0 - t * t);
                }
                Op::Atan(a) => {
                    let va = vals[a];
                    adjs[a] += adj / (1.0 + va * va);
                }
                Op::MinImage(a, b) => {
                    let shift = (vals[a] / vals[b]).round();
                    adjs[a] += adj;
                    adjs[b] -= adj * shift;
                }
            }
        }

        energy
    }
}

#[derive(Clone, Debug, PartialEq)]
enum Token {
    Number(f64),
    Ident(String),
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    LParen,
    RParen,
    Comma,
}

fn tokenize(input: &str) -> Result<Vec<Token>, String> {
    let bytes = input.as_bytes();
    let mut tokens = Vec::new();
    let mut i = 0;

    while i < bytes.len() {
        let ch = bytes[i] as char;
        if ch.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        match ch {
            '+' => {
                tokens.push(Token::Plus);
                i += 1;
            }
            '-' => {
                tokens.push(Token::Minus);
                i += 1;
            }
            '*' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'*' {
                    tokens.push(Token::Caret);
                    i += 2;
                } else {
                    tokens.push(Token::Star);
                    i += 1;
                }
            }
            '/' => {
                tokens.push(Token::Slash);
                i += 1;
            }
            '^' => {
                tokens.push(Token::Caret);
                i += 1;
            }
            '(' => {
                tokens.push(Token::LParen);
                i += 1;
            }
            ')' => {
                tokens.push(Token::RParen);
                i += 1;
            }
            ',' => {
                tokens.push(Token::Comma);
                i += 1;
            }
            c if c.is_ascii_digit() || c == '.' => {
                let start = i;
                while i < bytes.len() && (bytes[i] as char).is_ascii_digit() {
                    i += 1;
                }
                if i < bytes.len() && bytes[i] == b'.' {
                    i += 1;
                    while i < bytes.len() && (bytes[i] as char).is_ascii_digit() {
                        i += 1;
                    }
                }
                if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
                    i += 1;
                    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
                        i += 1;
                    }
                    let exp_start = i;
                    while i < bytes.len() && (bytes[i] as char).is_ascii_digit() {
                        i += 1;
                    }
                    if i == exp_start {
                        return Err(format!("invalid scientific notation at byte {start}"));
                    }
                }
                let slice = &input[start..i];
                let val: f64 = slice
                    .parse()
                    .map_err(|_| format!("invalid number literal '{slice}'"))?;
                if !val.is_finite() {
                    return Err(format!("non-finite literal '{slice}'"));
                }
                tokens.push(Token::Number(val));
            }
            c if c.is_ascii_alphabetic() || c == '_' => {
                let start = i;
                while i < bytes.len()
                    && ((bytes[i] as char).is_ascii_alphanumeric() || bytes[i] == b'_')
                {
                    i += 1;
                }
                tokens.push(Token::Ident(input[start..i].to_string()));
            }
            other => {
                return Err(format!("unexpected character '{other}' at byte {i}"));
            }
        }
    }

    Ok(tokens)
}

struct Parser<'a> {
    tokens: &'a [Token],
    pos: usize,
    var_map: &'a HashMap<String, usize>,
    parameters: &'a HashMap<String, f64>,
    ops: Vec<Op>,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn push(&mut self, op: Op) -> usize {
        let idx = self.ops.len();
        self.ops.push(op);
        idx
    }

    fn const_value(&self, idx: usize) -> Option<f64> {
        match self.ops[idx] {
            Op::Const(c) => Some(c),
            _ => None,
        }
    }

    // expr := term (('+' | '-') term)*
    fn parse_expr(&mut self) -> Result<usize, String> {
        let mut lhs = self.parse_term()?;
        while let Some(tok) = self.peek() {
            match tok {
                Token::Plus => {
                    self.pos += 1;
                    let rhs = self.parse_term()?;
                    lhs = self.push(Op::Add(lhs, rhs));
                }
                Token::Minus => {
                    self.pos += 1;
                    let rhs = self.parse_term()?;
                    lhs = self.push(Op::Sub(lhs, rhs));
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    // term := unary (('*' | '/') unary)*
    fn parse_term(&mut self) -> Result<usize, String> {
        let mut lhs = self.parse_unary()?;
        while let Some(tok) = self.peek() {
            match tok {
                Token::Star => {
                    self.pos += 1;
                    let rhs = self.parse_unary()?;
                    lhs = self.push(Op::Mul(lhs, rhs));
                }
                Token::Slash => {
                    self.pos += 1;
                    let rhs = self.parse_unary()?;
                    lhs = self.push(Op::Div(lhs, rhs));
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    // unary := ('+' | '-') unary | power
    fn parse_unary(&mut self) -> Result<usize, String> {
        match self.peek() {
            Some(Token::Plus) => {
                self.pos += 1;
                self.parse_unary()
            }
            Some(Token::Minus) => {
                self.pos += 1;
                let inner = self.parse_unary()?;
                if let Some(c) = self.const_value(inner) {
                    self.ops[inner] = Op::Const(-c);
                    Ok(inner)
                } else {
                    Ok(self.push(Op::Neg(inner)))
                }
            }
            _ => self.parse_power(),
        }
    }

    // power := primary ('^' unary)?   (right-associative; allows x^-2)
    fn parse_power(&mut self) -> Result<usize, String> {
        let base = self.parse_primary()?;
        if matches!(self.peek(), Some(Token::Caret)) {
            self.pos += 1;
            let exp = self.parse_unary()?;
            Ok(self.emit_pow(base, exp))
        } else {
            Ok(base)
        }
    }

    fn emit_pow(&mut self, base: usize, exp: usize) -> usize {
        if let Some(c) = self.const_value(exp) {
            if c.fract() == 0.0 && c.abs() <= 1000.0 {
                return self.push(Op::PowInt(base, c as i32));
            }
        }
        self.push(Op::Pow(base, exp))
    }

    fn parse_primary(&mut self) -> Result<usize, String> {
        match self.peek().cloned() {
            Some(Token::Number(val)) => {
                self.pos += 1;
                Ok(self.push(Op::Const(val)))
            }
            Some(Token::LParen) => {
                self.pos += 1;
                let inner = self.parse_expr()?;
                if !matches!(self.peek(), Some(Token::RParen)) {
                    return Err("expected closing ')'".to_string());
                }
                self.pos += 1;
                Ok(inner)
            }
            Some(Token::Ident(name)) => {
                self.pos += 1;
                if matches!(self.peek(), Some(Token::LParen)) {
                    self.parse_call(&name)
                } else if let Some(&axis) = self.var_map.get(&name) {
                    Ok(self.push(Op::Var(axis)))
                } else if let Some(&val) = self.parameters.get(&name) {
                    Ok(self.push(Op::Const(val)))
                } else if name == "pi" {
                    Ok(self.push(Op::Const(std::f64::consts::PI)))
                } else if name == "e" {
                    Ok(self.push(Op::Const(std::f64::consts::E)))
                } else {
                    Err(format!(
                        "unknown identifier '{name}'; declare it in variables or parameters"
                    ))
                }
            }
            other => Err(format!("unexpected token {other:?} in expression")),
        }
    }

    fn parse_call(&mut self, name: &str) -> Result<usize, String> {
        self.pos += 1; // consume '('
        let mut args = Vec::new();
        if !matches!(self.peek(), Some(Token::RParen)) {
            loop {
                args.push(self.parse_expr()?);
                if matches!(self.peek(), Some(Token::Comma)) {
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }
        if !matches!(self.peek(), Some(Token::RParen)) {
            return Err(format!("expected ')' after arguments to '{name}'"));
        }
        self.pos += 1;

        let check_arity = |expected: usize| -> Result<(), String> {
            if args.len() != expected {
                Err(format!(
                    "function '{name}' expects {expected} argument(s), got {}",
                    args.len()
                ))
            } else {
                Ok(())
            }
        };

        match name {
            "sin" => {
                check_arity(1)?;
                Ok(self.push(Op::Sin(args[0])))
            }
            "cos" => {
                check_arity(1)?;
                Ok(self.push(Op::Cos(args[0])))
            }
            "tan" => {
                check_arity(1)?;
                Ok(self.push(Op::Tan(args[0])))
            }
            "exp" => {
                check_arity(1)?;
                Ok(self.push(Op::Exp(args[0])))
            }
            "ln" | "log" => {
                check_arity(1)?;
                Ok(self.push(Op::Ln(args[0])))
            }
            "sqrt" => {
                check_arity(1)?;
                Ok(self.push(Op::Sqrt(args[0])))
            }
            "abs" => {
                check_arity(1)?;
                Ok(self.push(Op::Abs(args[0])))
            }
            "sinh" => {
                check_arity(1)?;
                Ok(self.push(Op::Sinh(args[0])))
            }
            "cosh" => {
                check_arity(1)?;
                Ok(self.push(Op::Cosh(args[0])))
            }
            "tanh" => {
                check_arity(1)?;
                Ok(self.push(Op::Tanh(args[0])))
            }
            "atan" => {
                check_arity(1)?;
                Ok(self.push(Op::Atan(args[0])))
            }
            "sq" => {
                check_arity(1)?;
                Ok(self.push(Op::PowInt(args[0], 2)))
            }
            "pow" => {
                check_arity(2)?;
                Ok(self.emit_pow(args[0], args[1]))
            }
            "min_image" => {
                check_arity(2)?;
                Ok(self.push(Op::MinImage(args[0], args[1])))
            }
            other => Err(format!("unknown function '{other}'")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reverse_ad_matches_finite_differences_in_2d() {
        let mut params = HashMap::new();
        params.insert("h".to_string(), 3.5);
        params.insert("k".to_string(), 2.0);
        let expr = CompiledExpression::compile(
            "h*(x**2 - 1)^2 + 0.5*sin(3*x*y) + 0.5*k*(y - 0.3*x)^2 + ln(1 + exp(-x)) + tanh(y)",
            &["x".to_string(), "y".to_string()],
            &params,
        )
        .unwrap();

        let p = [0.65, -0.45];
        let mut grad = [0.0; 2];
        let _ = expr.accumulate_energy_and_grad(&p, &mut grad);

        let eps = 1e-6;
        for d in 0..2 {
            let mut xp = p;
            let mut xm = p;
            xp[d] += eps;
            xm[d] -= eps;
            let mut scratch = [0.0; 2];
            let ep = expr.accumulate_energy_and_grad(&xp, &mut scratch);
            let em = expr.accumulate_energy_and_grad(&xm, &mut scratch);
            let fd = (ep - em) / (2.0 * eps);
            assert!(
                (grad[d] - fd).abs() < 1e-6,
                "dim={d}: ad={} fd={}",
                grad[d],
                fd
            );
        }
    }

    #[test]
    fn unary_precedence_with_power() {
        let expr =
            CompiledExpression::compile("-x^2 + 2^3^2", &["x".to_string()], &HashMap::new())
                .unwrap();
        let mut grad = [0.0];
        let val = expr.accumulate_energy_and_grad(&[3.0], &mut grad);
        assert!((val - (-9.0 + 512.0)).abs() < 1e-12);
        assert!((grad[0] - (-6.0)).abs() < 1e-12);
    }
}
