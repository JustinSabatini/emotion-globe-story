from __future__ import annotations

from pathlib import Path

import plotly.express as px

from vad_utils import (
    add_intensity,
    build_cluster_centers,
    decode_vmf_guided_path,
    load_vad_data,
    load_vad_pairs,
    train_svae,
)


def build_demo(output_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    data_path = repo_root / "data" / "emotion_vad_unique.csv"
    pair_path = repo_root / "data" / "emotion_vad_pairs.csv"

    df = add_intensity(load_vad_data(data_path))
    model, encoded_df = train_svae(df, latent_dim=2)
    pairs_df = load_vad_pairs(pair_path)
    decoded_path = decode_vmf_guided_path(
        model=model,
        vad_df=encoded_df,
        pairs_df=pairs_df.head(8),
        steps_per_pair=7,
        kappa=8.0,
    )
    centers = build_cluster_centers(encoded_df)

    fig = px.scatter_3d(
        encoded_df,
        x="valence",
        y="arousal",
        z="dominance",
        color="svae_1",
        hover_name="emotion",
        hover_data={"example": True, "svae_2": True},
        title="Emotion Globe: VAD + SVAE + vMF-Driven Decoder Path",
    )
    fig.update_traces(marker=dict(size=6, opacity=0.85))

    fig.add_scatter3d(
        x=centers["valence"],
        y=centers["arousal"],
        z=centers["dominance"],
        mode="markers+text",
        text=centers["cluster"],
        marker=dict(size=7, color="#2a6fdf"),
        name="Cluster centers",
    )

    if not decoded_path.empty:
        hover_text = [
            f"{src}→{tgt} step {step}<br>decoded as: {emotion}"
            for src, tgt, step, emotion in zip(
                decoded_path["source_emotion"],
                decoded_path["target_emotion"],
                decoded_path["step_index"],
                decoded_path["decoded_emotion"],
            )
        ]
        fig.add_scatter3d(
            x=decoded_path["valence"],
            y=decoded_path["arousal"],
            z=decoded_path["dominance"],
            mode="lines+markers",
            line=dict(color="#ef4444", width=4),
            marker=dict(size=3, color="#ef4444"),
            name="vMF-guided decoded path",
            hovertext=hover_text,
            hoverinfo="text",
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(output_path, include_plotlyjs="cdn")


if __name__ == "__main__":
    build_demo(Path(__file__).resolve().parents[1] / "docs" / "index.html")
