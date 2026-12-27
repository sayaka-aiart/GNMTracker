"""Create the reduced GNM tracking head for both local and installed builds."""
import json


def pack_head(source, target, engine_paths):
    """Subset the original GNM v4 data losslessly, leaving source models intact."""
    import numpy as np

    from src.detail import check_layout
    from src.head import TRACKING_HEAD, template_edges

    def indices(folder):
        data = json.loads((folder / "metadata.json").read_text(encoding="utf8"))
        return np.asarray(
            data["signatures"][0]["tasks"][0]["landmarks"]["landmark_indices"], np.int32
        )

    ids = indices(engine_paths[0])
    if len(ids) != 729 or any(not np.array_equal(ids, indices(p)) for p in engine_paths[1:]):
        raise ValueError("All included GLR engines must use the same 729 vertices")
    check_layout(ids)
    vertices, edges, strength = template_edges(source)
    selected, remap = np.unique(edges.ravel(), return_inverse=True)
    with np.load(source, allow_pickle=False) as model:
        data = {
            k: model[k]
            for k in (
                "joint_names",
                "template_joint_positions",
                "joint_identity_basis",
                "vertex_group_names",
            )
        }
        data["template_vertex_positions"] = model["template_vertex_positions"][ids]
        for name in (
            "vertex_identity_basis",
            "expression_basis",
            "skinning_weights",
            "vertex_groups",
        ):
            data[name] = np.ascontiguousarray(model[name][:, ids])
        offsets = model["pose_correctives_regressor"].reshape(36, -1, 3)
        data["pose_correctives_regressor"] = np.ascontiguousarray(offsets[:, ids])
    target.mkdir(parents=True, exist_ok=True)
    path = target / TRACKING_HEAD
    pending = path.with_suffix(".tmp.npz")
    np.savez(
        pending,
        landmark_indices=ids,
        preview_vertices=vertices[selected],
        preview_edges=remap.reshape(edges.shape),
        preview_strength=strength,
        **data,
    )
    pending.replace(path)
