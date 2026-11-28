"""Ponto de entrada principal para orquestração das simulações e análises."""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np

from analysis import (
    export_results_csv,
    export_results_latex,
    plot_robustness_comparison,
    plot_waiting_time_evolution,
    results_to_dataframe,
)
from config import BASE_SEED, CONFIDENCE_LEVEL, M, N, NOMINAL, PATHS, PERTURBED, R, REGIMES
from maxplus import (
    ONE,
    ZERO,
    causalize_feedback,
    eigenvalue,
    left_residuation,
    otimes,
    right_residuation,
)
from simulation import (
    ScenarioResult,
    build_default_controllers,
    get_surrogate_matrices,
    run_scenario,
)


def _format_mp_vector(matrix: np.ndarray) -> str:
    """Formata uma matriz/vetor linha Max-Plus exibindo ZERO como '-inf'."""
    entries = [
        "-inf" if val == ZERO else f"{val:.1f}"
        for val in np.asarray(matrix, dtype=np.float64).ravel()
    ]
    return "[" + ", ".join(entries) + "]"


def run_algebraic_verification() -> None:
    """Recalcula e imprime a verificação algébrica do Modelo Surrogate (T1=3, T2=4)."""
    print("=" * 84)
    print("ETAPA 1 — VERIFICAÇÃO ALGÉBRICA DO MODELO SURROGATE (T1 = 3.0, T2 = 4.0)")
    print("=" * 84)

    A, B, C1, C2 = get_surrogate_matrices()
    v = np.asarray(otimes(B, ONE), dtype=np.float64)

    lam = eigenvalue(A)
    rho_theoretical = 1.0 / lam
    print(f"Autovalor em malha aberta : lambda(A) = {lam:.4f}")
    print(f"Taxa teórica máxima       : rho = 1 / lambda(A) = {rho_theoretical:.4f} peças/u.t.")
    print(f"Vetor de estado v = B (*) 1 : {_format_mp_vector(v)}")
    print("-" * 84)

    # Cenário 2 — Realimentação em z1 (C1)
    left_part = left_residuation(B, otimes(lam, v))
    f_max_c1 = right_residuation(left_part, otimes(C1, v))
    l_c1, f_causal_c1 = causalize_feedback(A, B, C1, f_max_c1)
    print("Cenário 2 — Realimentação em z1 (C1):")
    print(f"  F_max (não causal)      = {float(np.asarray(f_max_c1).item()):.1f}")
    print(f"  Causalização            : l = {l_c1} (atraso efetivo m = l + 1 = {l_c1 + 1})")
    print(f"  F_causal                = {_format_mp_vector(f_causal_c1)}")

    # Cenário 3 — Realimentação em z2 (C2)
    f_max_c2 = right_residuation(left_part, otimes(C2, v))
    l_c2, f_causal_c2 = causalize_feedback(A, B, C2, f_max_c2)
    print("Cenário 3 — Realimentação Causalizada em z1 e z2 (C2):")
    print(f"  F_max (não causal)      = {float(np.asarray(f_max_c2).item()):.1f}")
    print(f"  Causalização            : l = {l_c2} (atraso efetivo m = l + 1 = {l_c2 + 1})")
    print(f"  F_causal                = {_format_mp_vector(f_causal_c2)}")

    # Cenário 4 — Controle Dinâmico Recursivo em y = z2
    lam_bc2 = eigenvalue(otimes(B, C2))
    m_dynamic = math.ceil(lam_bc2 / lam)
    print("Cenário 4 — Controle Dinâmico Recursivo em y = z2:")
    print(f"  alpha = lambda(A)       = {lam:.1f}")
    print(f"  lambda(B otimes C2)     = {lam_bc2:.1f}")
    print(f"  m = ceil(16.0 / 4.0)    = {m_dynamic}")
    print()


def run_experiments() -> list[ScenarioResult]:
    """Executa as 8 baterias de simulação (4 cenários x 2 regimes) e exibe resumo."""
    print("=" * 84)
    print(
        f"ETAPA 2 — SIMULAÇÕES ESTOCÁSTICAS "
        f"(R={R}, N={N}, M={M}, IC={int(CONFIDENCE_LEVEL * 100)}%, seed={BASE_SEED})"
    )
    print("=" * 84)

    controllers = build_default_controllers()
    results: list[ScenarioResult] = []

    for regime in REGIMES.values():
        print(
            f"\nRegime {regime.name} "
            f"[T1 ~ U{regime.T1} (média {regime.t1_mean:.1f}), "
            f"T2 ~ U{regime.T2} (média {regime.t2_mean:.1f})]:"
        )
        for controller in controllers:
            res = run_scenario(
                controller=controller,
                regime_name=regime.name,
                t1_bounds=regime.T1,
                t2_bounds=regime.T2,
                n_replications=R,
                n_pieces=N,
                warmup=M,
                base_seed=BASE_SEED,
                confidence_level=CONFIDENCE_LEVEL,
            )
            results.append(res)

    df = results_to_dataframe(results)
    print("\nResumo Consolidado das Simulações:")
    header = (
        f"{'Regime':<10} | {'Cenário':<46} | {'W Médio':>9} | {'Var(W)':>10} | "
        f"{'IC 95% (W)':<21} | {'Rho Médio':>9} | {'Estável':<7}"
    )
    print("-" * len(header))
    print(header)
    print("-" * len(header))
    for _, row in df.iterrows():
        ic_w = f"[{row['W_IC_Inf']:.2f}, {row['W_IC_Sup']:.2f}]"
        estavel_str = "Sim" if bool(row["Estavel"]) else "Não"
        print(
            f"{row['Regime']:<10} | {row['Cenario']:<46} | "
            f"{row['W_Medio']:>9.2f} | {row['W_Variancia']:>10.4f} | "
            f"{ic_w:<21} | {row['Rho_Medio']:>9.4f} | {estavel_str:<7}"
        )
    print("-" * len(header))
    print()

    return results


def generate_outputs(results: list[ScenarioResult]) -> list[Path]:
    """Gera figuras (.pdf/.png), arquivos CSV e tabela LaTeX (.tex) em outputs/."""
    print("=" * 84)
    print("ETAPA 3 — GERAÇÃO DE FIGURAS, DADOS CSV E TABELA LATEX")
    print("=" * 84)

    nom_pdf, nom_png = plot_waiting_time_evolution(
        results=results,
        regime_name=NOMINAL.name,
        output_dir=PATHS.figures,
        warmup=M,
    )
    pert_pdf, pert_png = plot_waiting_time_evolution(
        results=results,
        regime_name=PERTURBED.name,
        output_dir=PATHS.figures,
        warmup=M,
    )
    rob_pdf, rob_png = plot_robustness_comparison(
        results=results,
        output_dir=PATHS.figures,
    )

    summary_csv = export_results_csv(results=results, output_dir=PATHS.data)
    details_csv = PATHS.data / "replication_details.csv"
    latex_tex = export_results_latex(results=results, output_dir=PATHS.tables)

    artifacts = [
        summary_csv,
        details_csv,
        nom_pdf,
        nom_png,
        pert_pdf,
        pert_png,
        rob_pdf,
        rob_png,
        latex_tex,
    ]
    print("Artefatos gerados com sucesso:")
    for path in artifacts:
        print(f"  - {path.relative_to(PATHS.root)}")
    print()

    return artifacts


def main() -> None:
    """Executa o pipeline completo: verificação algébrica, simulações e artefatos."""
    start = time.perf_counter()

    run_algebraic_verification()
    results = run_experiments()
    generate_outputs(results)

    elapsed = time.perf_counter() - start
    print("=" * 84)
    print(f"Pipeline concluído com sucesso em {elapsed:.2f} s.")
    print("=" * 84)


if __name__ == "__main__":
    main()
