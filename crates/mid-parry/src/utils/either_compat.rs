// Modified by Mid Engine (Apache-2.0): switched `Error` impl to `core::error::Error` and documented public items (Deps Step 2).
// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-parry.md, section "crates/mid-parry/src/utils/either_compat.rs"
// ============================================================================
//! Zero-dependency drop-in replacement for the `either` crate (used in 18 files
//! of `parry/src`).

use core::fmt;

/// A sum type holding either a `Left(L)` or `Right(R)` value.
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum Either<L, R> {
    /// The left variant.
    Left(L),
    /// The right variant.
    Right(R),
}

impl<L, R> Either<L, R> {
    #[inline]
    /// Returns `true` if this value is `Left`.
    pub fn is_left(&self) -> bool {
        matches!(self, Either::Left(_))
    }

    #[inline]
    /// Returns `true` if this value is `Right`.
    pub fn is_right(&self) -> bool {
        matches!(self, Either::Right(_))
    }

    #[inline]
    /// Converts `Left(l)` into `Some(l)`, returning `None` for `Right`.
    pub fn left(self) -> Option<L> {
        match self {
            Either::Left(l) => Some(l),
            Either::Right(_) => None,
        }
    }

    #[inline]
    /// Converts `Right(r)` into `Some(r)`, returning `None` for `Left`.
    pub fn right(self) -> Option<R> {
        match self {
            Either::Left(_) => None,
            Either::Right(r) => Some(r),
        }
    }

    #[inline]
    /// Borrows the inner value.
    pub fn as_ref(&self) -> Either<&L, &R> {
        match self {
            Either::Left(l) => Either::Left(l),
            Either::Right(r) => Either::Right(r),
        }
    }

    #[inline]
    /// Mutably borrows the inner value.
    pub fn as_mut(&mut self) -> Either<&mut L, &mut R> {
        match self {
            Either::Left(l) => Either::Left(l),
            Either::Right(r) => Either::Right(r),
        }
    }

    #[inline]
    /// Applies `f` if `Left`, leaving `Right` unchanged.
    pub fn map_left<F, M>(self, f: F) -> Either<M, R>
    where
        F: FnOnce(L) -> M,
    {
        match self {
            Either::Left(l) => Either::Left(f(l)),
            Either::Right(r) => Either::Right(r),
        }
    }

    #[inline]
    /// Applies `f` if `Right`, leaving `Left` unchanged.
    pub fn map_right<F, M>(self, f: F) -> Either<L, M>
    where
        F: FnOnce(R) -> M,
    {
        match self {
            Either::Left(l) => Either::Left(l),
            Either::Right(r) => Either::Right(f(r)),
        }
    }

    #[inline]
    /// Reduces either variant into `T` using `f` for `Left` and `g` for `Right`.
    pub fn either<F, G, T>(self, f: F, g: G) -> T
    where
        F: FnOnce(L) -> T,
        G: FnOnce(R) -> T,
    {
        match self {
            Either::Left(l) => f(l),
            Either::Right(r) => g(r),
        }
    }
}

impl<T> Either<T, T> {
    #[inline]
    /// Extracts the inner value when both variants have the same type.
    pub fn into_inner(self) -> T {
        match self {
            Either::Left(v) | Either::Right(v) => v,
        }
    }
}

impl<L, R> Iterator for Either<L, R>
where
    L: Iterator,
    R: Iterator<Item = L::Item>,
{
    type Item = L::Item;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Either::Left(l) => l.next(),
            Either::Right(r) => r.next(),
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            Either::Left(l) => l.size_hint(),
            Either::Right(r) => r.size_hint(),
        }
    }
}

impl<L: fmt::Display, R: fmt::Display> fmt::Display for Either<L, R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Either::Left(l) => fmt::Display::fmt(l, f),
            Either::Right(r) => fmt::Display::fmt(r, f),
        }
    }
}

impl<L: core::error::Error, R: core::error::Error> core::error::Error for Either<L, R> {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Either::Left(l) => l.source(),
            Either::Right(r) => r.source(),
        }
    }
}
