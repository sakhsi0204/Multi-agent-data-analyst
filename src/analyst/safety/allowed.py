"""The SQL that model-written queries may use. Anything that is not listed here is refused."""

from sqlglot import exp

# Every kind of syntax node, including the functions that sqlglot knows by type
NODES = frozenset({
    # Structure
    exp.Select, exp.Union, exp.Intersect, exp.Except, exp.Subquery, exp.With, exp.CTE,
    exp.From, exp.Join, exp.Lateral, exp.Where, exp.Group, exp.Having, exp.Order, exp.Ordered,
    exp.Limit, exp.Offset, exp.Fetch, exp.LimitOptions, exp.Distinct, exp.Table, exp.TableAlias,
    exp.Column, exp.Identifier, exp.Alias, exp.Star, exp.Paren, exp.Tuple, exp.Var,
    exp.Literal, exp.RawString, exp.Null, exp.Boolean,
    # Windows and aggregates
    exp.Window, exp.WindowSpec, exp.Filter, exp.WithinGroup,
    # Operators
    exp.Add, exp.Sub, exp.Mul, exp.Div, exp.IntDiv, exp.Mod, exp.Neg, exp.Pos, exp.DPipe,
    exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.NullSafeEQ, exp.NullSafeNEQ,
    exp.And, exp.Or, exp.Not, exp.Is, exp.In, exp.Between, exp.Like, exp.ILike, exp.Escape,
    exp.Glob, exp.RegexpLike, exp.Exists, exp.Any, exp.All, exp.Collate, exp.AtTimeZone,
    # Conditions and conversions
    exp.Case, exp.If, exp.Coalesce, exp.Nullif, exp.Greatest, exp.Least,
    exp.Cast, exp.DataType, exp.DataTypeParam, exp.Interval,
    # Totals and rankings
    exp.Count, exp.Sum, exp.Avg, exp.Min, exp.Max, exp.GroupConcat, exp.Stddev, exp.StddevPop,
    exp.StddevSamp, exp.Variance, exp.VariancePop, exp.Corr, exp.Mode, exp.PercentileCont,
    exp.PercentileDisc, exp.LogicalOr, exp.LogicalAnd, exp.RowNumber, exp.Rank, exp.DenseRank,
    exp.PercentRank, exp.CumeDist, exp.Ntile, exp.Lag, exp.Lead, exp.FirstValue, exp.LastValue,
    exp.NthValue,
    # Numbers
    exp.Abs, exp.Ceil, exp.Floor, exp.Round, exp.Trunc, exp.Sqrt, exp.Pow, exp.Exp, exp.Ln,
    exp.Log, exp.Sign,
    # Text. LPAD, RPAD and REPEAT are left out: one call can fill the server's memory
    exp.Lower, exp.Upper, exp.Length, exp.Trim, exp.Substring, exp.Replace, exp.StrPosition,
    exp.Concat, exp.ConcatWs, exp.Left, exp.Right, exp.Reverse, exp.SplitPart, exp.Initcap,
    exp.RegexpReplace, exp.Chr,
    # Dates
    exp.Date, exp.Time, exp.Datetime, exp.CurrentDate, exp.CurrentTimestamp, exp.Extract,
    exp.TimestampTrunc, exp.TimeToStr, exp.TsOrDsToTimestamp, exp.StrToDate, exp.StrToTime,
    exp.DateFromParts,
})  # fmt: skip

# Functions that sqlglot knows only by name
NAMED_FUNCTIONS = {
    "postgres": frozenset({"age"}),
    "sqlite": frozenset(
        {"date", "time", "datetime", "julianday", "strftime", "unixepoch", "total", "printf"}
    ),
}

# CAST can also look up database objects ('name'::regclass), so types are listed too
_TYPES = exp.DataType.Type
TYPES = frozenset({
    _TYPES.BOOLEAN, _TYPES.SMALLINT, _TYPES.INT, _TYPES.BIGINT, _TYPES.DECIMAL, _TYPES.FLOAT,
    _TYPES.DOUBLE, _TYPES.CHAR, _TYPES.VARCHAR, _TYPES.TEXT, _TYPES.DATE, _TYPES.DATETIME,
    _TYPES.TIME, _TYPES.TIMESTAMP, _TYPES.TIMESTAMPTZ, _TYPES.INTERVAL,
})  # fmt: skip

# PostgreSQL returns server details for these names, unless they are quoted
KEYWORD_COLUMNS = frozenset(
    {"user", "current_role", "current_catalog", "current_schema", "system_user"}
)
