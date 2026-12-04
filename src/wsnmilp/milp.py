"""
Camada mínima de modelagem MILP, independente de solver.

Os modelos são construídos uma única vez como dados (variáveis, linhas
esparsas e objetivo) e enviados ao backend escolhido (Gurobi, HiGHS ou SCIP).
Isso permite comparar solvers sobre exatamente a mesma formulação, sem
reimplementar o modelo para cada API.

Uso:
    m = LinearModel("exemplo")
    x = m.add_var(ub=10)
    y = m.add_var(vtype=BINARY)
    m.add_constr(x - 10 * y, "<=", 0)
    res = m.solve(objective=x + 3 * y, solver="highs")
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

INF = math.inf
CONTINUOUS, BINARY, INTEGER = "C", "B", "I"
SOLVERS = ("gurobi", "highs", "scip")


# ======================================================================
# Expressões lineares
# ======================================================================
class Var:
    """Referência a uma coluna do modelo (apenas o índice)."""

    __slots__ = ("idx",)

    def __init__(self, idx: int):
        self.idx = idx

    def expr(self) -> "LinExpr":
        return LinExpr({self.idx: 1.0})

    def __add__(self, o):
        return self.expr() + o

    __radd__ = __add__

    def __sub__(self, o):
        return self.expr() - o

    def __rsub__(self, o):
        return self.expr() * -1.0 + o

    def __mul__(self, c):
        return self.expr() * c

    __rmul__ = __mul__

    def __neg__(self):
        return self.expr() * -1.0

    def __repr__(self):
        return f"Var({self.idx})"


class LinExpr:
    """Expressão linear sum_k a_k x_k + const (dict índice -> coeficiente)."""

    __slots__ = ("terms", "const")

    def __init__(self, terms: dict[int, float] | None = None, const: float = 0.0):
        self.terms = dict(terms) if terms else {}
        self.const = float(const)

    @staticmethod
    def of(obj) -> "LinExpr":
        if isinstance(obj, LinExpr):
            return obj
        if isinstance(obj, Var):
            return obj.expr()
        return LinExpr(const=float(obj))

    def copy(self) -> "LinExpr":
        return LinExpr(self.terms, self.const)

    def _iadd(self, o, sign: float = 1.0) -> "LinExpr":
        if isinstance(o, Var):
            self.terms[o.idx] = self.terms.get(o.idx, 0.0) + sign
        elif isinstance(o, LinExpr):
            for k, v in o.terms.items():
                self.terms[k] = self.terms.get(k, 0.0) + sign * v
            self.const += sign * o.const
        else:
            self.const += sign * float(o)
        return self

    def __add__(self, o):
        return self.copy()._iadd(o)

    __radd__ = __add__

    def __sub__(self, o):
        return self.copy()._iadd(o, -1.0)

    def __rsub__(self, o):
        return (self * -1.0)._iadd(o)

    def __mul__(self, c):
        c = float(c)
        return LinExpr({k: c * v for k, v in self.terms.items()}, c * self.const)

    __rmul__ = __mul__

    def __neg__(self):
        return self * -1.0

    def __repr__(self):
        return f"LinExpr({len(self.terms)} termos, const={self.const})"


def lin_sum(items: Iterable) -> LinExpr:
    """Soma eficiente (equivalente a quicksum)."""
    acc = LinExpr()
    for it in items:
        acc._iadd(it)
    return acc


# ======================================================================
# Resultado
# ======================================================================
@dataclass
class Result:
    solver: str
    status: str                 # optimal | time_limit | infeasible | unbounded | other
    has_solution: bool
    objective: float | None
    bound: float | None
    gap: float | None
    runtime: float              # segundos (tempo do solver; soma das fases se lexicográfico)
    nodes: int | None
    x: np.ndarray | None
    phases: list[dict] = field(default_factory=list)

    def value(self, obj) -> float:
        if self.x is None:
            raise RuntimeError(f"Sem solução disponível (status={self.status}).")
        if isinstance(obj, Var):
            return float(self.x[obj.idx])
        e = LinExpr.of(obj)
        return float(sum(c * self.x[k] for k, c in e.terms.items()) + e.const)

    def summary(self) -> dict:
        return {
            "solver": self.solver, "status": self.status,
            "has_solution": self.has_solution, "objective": self.objective,
            "bound": self.bound, "gap": self.gap, "runtime_s": self.runtime,
            "nodes": self.nodes, "phases": self.phases,
        }


# ======================================================================
# Modelo
# ======================================================================
class LinearModel:
    def __init__(self, name: str = "model"):
        self.name = name
        self.lb: list[float] = []
        self.ub: list[float] = []
        self.vtype: list[str] = []
        self.var_names: list[str | None] = []
        # linhas: lo <= sum coef * x <= hi
        self.row_idx: list[np.ndarray] = []
        self.row_val: list[np.ndarray] = []
        self.row_lo: list[float] = []
        self.row_hi: list[float] = []
        self.row_names: list[str | None] = []

    # ---------------- construção ----------------
    @property
    def num_vars(self) -> int:
        return len(self.lb)

    @property
    def num_constrs(self) -> int:
        return len(self.row_lo)

    @property
    def num_integer(self) -> int:
        return sum(t != CONTINUOUS for t in self.vtype)

    def add_var(self, lb: float = 0.0, ub: float = INF, vtype: str = CONTINUOUS,
                name: str | None = None) -> Var:
        if vtype == BINARY:
            lb, ub = max(lb, 0.0), min(ub, 1.0)
        self.lb.append(float(lb))
        self.ub.append(float(ub))
        self.vtype.append(vtype)
        self.var_names.append(name)
        return Var(len(self.lb) - 1)

    def add_constr(self, lhs, sense: str, rhs=0.0, name: str | None = None) -> int:
        """Adiciona lhs (sense) rhs, com sense em {'<=', '>=', '=='}."""
        e = LinExpr.of(lhs) - rhs
        terms = {k: v for k, v in e.terms.items() if v != 0.0}
        b = -e.const
        if sense == "<=":
            lo, hi = -INF, b
        elif sense == ">=":
            lo, hi = b, INF
        elif sense == "==":
            lo, hi = b, b
        else:
            raise ValueError(f"sense inválido: {sense!r}")
        if not terms:
            if lo - 1e-9 <= 0.0 <= hi + 1e-9:
                return -1  # restrição trivialmente satisfeita
            raise ValueError(f"Restrição constante inviável: {name or ''} (0 {sense} {b})")
        self.row_idx.append(np.fromiter(terms.keys(), dtype=np.int32, count=len(terms)))
        self.row_val.append(np.fromiter(terms.values(), dtype=float, count=len(terms)))
        self.row_lo.append(lo)
        self.row_hi.append(hi)
        self.row_names.append(name)
        return len(self.row_lo) - 1

    def _truncate_rows(self, n: int) -> None:
        for lst in (self.row_idx, self.row_val, self.row_lo, self.row_hi, self.row_names):
            del lst[n:]

    def objective_vector(self, objective) -> tuple[np.ndarray, float]:
        e = LinExpr.of(objective)
        c = np.zeros(self.num_vars)
        for k, v in e.terms.items():
            c[k] += v
        return c, e.const

    def stats(self) -> dict:
        nnz = int(sum(len(r) for r in self.row_idx))
        return {"vars": self.num_vars, "integer_vars": self.num_integer,
                "constrs": self.num_constrs, "nonzeros": nnz}

    # ---------------- resolução ----------------
    def solve(self, objective, solver: str = "highs", *, time_limit: float | None = None,
              mip_gap: float | None = None, threads: int | None = None,
              verbose: bool = False, iis_path: str | None = None,
              relax: bool = False, start: np.ndarray | None = None) -> Result:
        """
        Resolve o modelo; com relax=True, resolve a relaxação linear (todas contínuas).
        ``start``: solução inicial completa (um valor por variável), entregue ao solver
        como MIP start; o solver a verifica e a descarta se for inviável.
        """
        c, c0 = self.objective_vector(objective)
        if start is not None:
            start = np.asarray(start, dtype=float)
            if start.shape != (self.num_vars,):
                raise ValueError(f"start deve ter {self.num_vars} valores, tem {start.shape}")
            if relax:
                start = None
        opts = dict(time_limit=time_limit, mip_gap=mip_gap, threads=threads,
                    verbose=verbose, iis_path=iis_path, start=start)
        backends = {"gurobi": _solve_gurobi, "highs": _solve_highs, "scip": _solve_scip}
        if solver not in backends:
            raise ValueError(f"Solver desconhecido: {solver!r}. Opções: {SOLVERS}")
        saved = self.vtype
        if relax:
            self.vtype = [CONTINUOUS] * len(saved)
        try:
            return backends[solver](self, c, c0, **opts)
        finally:
            self.vtype = saved

    def solve_fixed(self, objective, fixed: dict, solver: str = "highs", **kw) -> Result:
        """
        Resolve a relaxação linear com as variáveis de ``fixed`` (Var -> valor) fixadas.
        Usado para completar uma solução heurística: fixado y, o resto de v2/v3 é
        contínuo e o LP dá o melhor roteamento para aquele y.
        """
        saved_lb, saved_ub = list(self.lb), list(self.ub)
        try:
            for v, val in fixed.items():
                self.lb[v.idx] = self.ub[v.idx] = float(val)
            return self.solve(objective, solver, relax=True, **kw)
        finally:
            self.lb, self.ub = saved_lb, saved_ub

    def solve_lexicographic(self, objectives: list, solver: str = "highs", *,
                            time_limit: float | None = None, abs_tol: float = 1e-6,
                            start: np.ndarray | None = None, chain_starts: bool = False,
                            **kw) -> Result:
        """
        Otimização lexicográfica genérica: resolve min f_1; fixa f_1 <= f_1* + tol;
        resolve min f_2; e assim por diante. O limite de tempo vale para o total.
        Se uma fase parar por tempo, usa o melhor valor incumbente como teto (a
        solução final deixa de ser certificadamente lexicográfica: status
        'time_limit').

        Se uma fase posterior terminar sem solução (por exemplo, por falta de
        tempo), devolve a solução da fase anterior, que satisfaz todas as
        restrições, com o objetivo avaliado na última função e o limitante da
        fase que falhou (válido: o teto imposto contém a solução lexicográfica).

        ``start`` é a solução inicial da fase 1. Com ``chain_starts``, cada fase
        seguinte recebe a solução da anterior, que é viável por construção.
        """
        n_rows = self.num_constrs
        phases, total, res, prev = [], 0.0, None, None
        try:
            for k, f in enumerate(objectives):
                tl = None if time_limit is None else max(1.0, time_limit - total)
                st = start if k == 0 else (prev.x if chain_starts and prev else None)
                res = self.solve(f, solver, time_limit=tl, start=st, **kw)
                total += res.runtime
                phases.append({"phase": k + 1, **{kk: vv for kk, vv in res.summary().items()
                                                   if kk != "phases"}})
                if not res.has_solution:
                    if prev is not None:
                        res = _fallback_to_previous(prev, res, objectives[-1])
                    break
                prev = res
                if k < len(objectives) - 1:
                    self.add_constr(f, "<=", res.objective + abs_tol, name=f"lex_phase{k + 1}")
        finally:
            self._truncate_rows(n_rows)
        res.runtime = total
        res.phases = phases
        if any(p["status"] != "optimal" for p in phases) and res.status == "optimal":
            res.status = "time_limit"
        return res


def rel_gap(objective: float, bound: float) -> float:
    """
    Gap relativo |melhor - limitante| / |melhor| (convenção de Gurobi e HiGHS).
    O SCIP divide pelo menor dos dois valores; usamos esta função para que o gap
    seja comparável entre solvers.
    """
    if not (math.isfinite(objective) and math.isfinite(bound)):
        return math.inf
    if abs(objective) < 1e-10:
        return 0.0 if abs(bound) < 1e-10 else math.inf
    return abs(objective - bound) / abs(objective)


def _fallback_to_previous(prev: Result, failed: Result, last_objective) -> Result:
    """Solução da fase anterior, reavaliada no último objetivo (ver solve_lexicographic)."""
    obj = prev.value(last_objective)
    bound = failed.bound if failed.bound is not None and math.isfinite(failed.bound) else None
    gap = rel_gap(obj, bound) if bound is not None else None
    return Result(solver=prev.solver, status="time_limit", has_solution=True, objective=obj,
                  bound=bound, gap=gap, runtime=0.0, nodes=failed.nodes, x=prev.x)


# ======================================================================
# Backends
# ======================================================================
def _sense_of(lo: float, hi: float) -> str:
    if lo == hi:
        return "=="
    if lo == -INF:
        return "<="
    if hi == INF:
        return ">="
    return "range"


def _solve_gurobi(m: LinearModel, c, c0, *, time_limit, mip_gap, threads, verbose, iis_path,
                  start=None):
    try:
        import gurobipy as gp
        from gurobipy import GRB
    except ImportError as e:
        raise RuntimeError("Backend 'gurobi' requer gurobipy e licença ativa.") from e

    env = gp.Env(empty=True)
    env.setParam("OutputFlag", int(bool(verbose)))
    env.start()
    g = gp.Model(m.name, env=env)
    vt = {CONTINUOUS: GRB.CONTINUOUS, BINARY: GRB.BINARY, INTEGER: GRB.INTEGER}
    xs = g.addVars(m.num_vars, lb=m.lb, ub=[GRB.INFINITY if u == INF else u for u in m.ub],
                   vtype=[vt[t] for t in m.vtype], obj=list(c))
    xs = [xs[i] for i in range(m.num_vars)]
    g.ObjCon = c0
    for idx, val, lo, hi in zip(m.row_idx, m.row_val, m.row_lo, m.row_hi):
        expr = gp.LinExpr(val.tolist(), [xs[i] for i in idx])
        s = _sense_of(lo, hi)
        if s == "==":
            g.addLConstr(expr, GRB.EQUAL, lo)
        elif s == "<=":
            g.addLConstr(expr, GRB.LESS_EQUAL, hi)
        elif s == ">=":
            g.addLConstr(expr, GRB.GREATER_EQUAL, lo)
        else:
            g.addRange(expr, lo, hi)
    if time_limit is not None:
        g.Params.TimeLimit = time_limit
    if mip_gap is not None:
        g.Params.MIPGap = mip_gap
    if threads is not None:
        g.Params.Threads = threads
    if start is not None:
        g.setAttr("Start", xs, start.tolist())
    g.optimize()

    smap = {GRB.OPTIMAL: "optimal", GRB.TIME_LIMIT: "time_limit", GRB.INFEASIBLE: "infeasible",
            GRB.INF_OR_UNBD: "infeasible", GRB.UNBOUNDED: "unbounded"}
    status = smap.get(g.Status, "other")
    if status == "infeasible" and iis_path:
        try:
            g.computeIIS()
            g.write(iis_path)
        except gp.GurobiError:
            pass
    has = g.SolCount > 0
    is_mip = m.num_integer > 0

    def _attr(name):
        try:
            return float(getattr(g, name))
        except (gp.GurobiError, AttributeError):
            return None

    return Result(
        solver="gurobi", status=status, has_solution=has,
        objective=_attr("ObjVal") if has else None,
        bound=_attr("ObjBound") if is_mip else (_attr("ObjVal") if has else None),
        gap=_attr("MIPGap") if (is_mip and has) else (0.0 if has else None),
        runtime=float(g.Runtime), nodes=int(g.NodeCount) if is_mip else 0,
        x=np.array([v.X for v in xs]) if has else None,
    )


def _solve_highs(m: LinearModel, c, c0, *, time_limit, mip_gap, threads, verbose, iis_path,
                 start=None):
    try:
        import highspy
    except ImportError as e:
        raise RuntimeError("Backend 'highs' requer highspy (pip install highspy).") from e

    h = highspy.Highs()
    h.setOptionValue("output_flag", bool(verbose))
    hinf = highspy.kHighsInf
    n = m.num_vars
    lb = np.array(m.lb)
    ub = np.array([hinf if u == INF else u for u in m.ub])
    h.addVars(n, lb, ub)
    h.changeColsCost(n, np.arange(n, dtype=np.int32), np.asarray(c, dtype=float))
    h.changeObjectiveOffset(c0)
    ints = np.array([i for i, t in enumerate(m.vtype) if t != CONTINUOUS], dtype=np.int32)
    if len(ints):
        h.changeColsIntegrality(len(ints), ints,
                                np.array([highspy.HighsVarType.kInteger] * len(ints)))
    if m.num_constrs:
        lens = np.array([len(r) for r in m.row_idx], dtype=np.int32)
        starts = np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int32)
        h.addRows(m.num_constrs,
                  np.array([-hinf if v == -INF else v for v in m.row_lo]),
                  np.array([hinf if v == INF else v for v in m.row_hi]),
                  int(lens.sum()), starts,
                  np.concatenate(m.row_idx).astype(np.int32),
                  np.concatenate(m.row_val).astype(float))
    if time_limit is not None:
        h.setOptionValue("time_limit", float(time_limit))
    if mip_gap is not None:
        h.setOptionValue("mip_rel_gap", float(mip_gap))
    if threads is not None:
        h.setOptionValue("threads", int(threads))
    if start is not None:
        sol = highspy.HighsSolution()
        sol.col_value = start.tolist()
        sol.value_valid = True
        h.setSolution(sol)

    t0 = time.perf_counter()
    h.run()
    runtime = time.perf_counter() - t0

    ms = h.getModelStatus()
    MS = highspy.HighsModelStatus
    smap = {MS.kOptimal: "optimal", MS.kTimeLimit: "time_limit", MS.kInfeasible: "infeasible",
            MS.kUnboundedOrInfeasible: "infeasible", MS.kUnbounded: "unbounded"}
    status = smap.get(ms, "other")
    info = h.getInfo()
    has = info.primal_solution_status == 2  # kSolutionStatusFeasible
    is_mip = len(ints) > 0
    obj = float(info.objective_function_value) if has else None
    return Result(
        solver="highs", status=status, has_solution=has, objective=obj,
        bound=float(info.mip_dual_bound) if is_mip else obj,
        gap=(float(info.mip_gap) if is_mip else 0.0) if has else None,
        runtime=runtime, nodes=int(info.mip_node_count) if is_mip else 0,
        x=np.array(h.getSolution().col_value) if has else None,
    )


def _solve_scip(m: LinearModel, c, c0, *, time_limit, mip_gap, threads, verbose, iis_path,
                start=None):
    try:
        from pyscipopt import Model, quicksum
    except ImportError as e:
        raise RuntimeError("Backend 'scip' requer pyscipopt (pip install pyscipopt).") from e

    s = Model(m.name)
    if not verbose:
        s.hideOutput()
    xs = [s.addVar(lb=None if l == -INF else l, ub=None if u == INF else u, vtype=t, obj=float(ci))
          for l, u, t, ci in zip(m.lb, m.ub, m.vtype, c)]
    if c0:
        s.addObjoffset(c0)
    for idx, val, lo, hi in zip(m.row_idx, m.row_val, m.row_lo, m.row_hi):
        expr = quicksum(float(a) * xs[i] for i, a in zip(idx, val))
        sense = _sense_of(lo, hi)
        if sense == "==":
            s.addCons(expr == lo)
        else:
            if lo != -INF:
                s.addCons(expr >= lo)
            if hi != INF:
                s.addCons(expr <= hi)
    if time_limit is not None:
        s.setParam("limits/time", float(time_limit))
    if mip_gap is not None:
        s.setParam("limits/gap", float(mip_gap))
    if start is not None:
        sol = s.createSol()
        for v, val in zip(xs, start.tolist()):
            if val != 0.0:
                s.setSolVal(sol, v, val)
        s.addSol(sol, free=True)
    s.optimize()

    st = s.getStatus()
    smap = {"optimal": "optimal", "timelimit": "time_limit", "infeasible": "infeasible",
            "inforunbd": "infeasible", "unbounded": "unbounded"}
    has = s.getNSols() > 0
    return Result(
        solver="scip", status=smap.get(st, "other"), has_solution=has,
        objective=float(s.getObjVal()) if has else None,
        bound=float(s.getDualbound()),
        gap=rel_gap(float(s.getObjVal()), float(s.getDualbound())) if has else None,
        runtime=float(s.getSolvingTime()), nodes=int(s.getNNodes()),
        x=np.array([s.getVal(v) for v in xs]) if has else None,
    )


def available_solvers() -> list[str]:
    out = []
    for name, mod in (("gurobi", "gurobipy"), ("highs", "highspy"), ("scip", "pyscipopt")):
        try:
            __import__(mod)
            out.append(name)
        except ImportError:
            pass
    return out


def solver_version(solver: str) -> str | None:
    try:
        if solver == "gurobi":
            import gurobipy
            return ".".join(map(str, gurobipy.gurobi.version()))
        if solver == "highs":
            import importlib.metadata as md
            return md.version("highspy")
        if solver == "scip":
            import importlib.metadata as md
            return md.version("pyscipopt")
    except Exception:
        return None
    return None
