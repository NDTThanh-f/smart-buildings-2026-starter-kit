import pytest

torch = pytest.importorskip("torch")

from src.models.policy_net import StudentPolicyNet


@pytest.mark.parametrize(
    "arch_type",
    [
        "attention",
        "attention_pe",
        "attention_pe_ctx",
        "gru",
        "mlp",
        "gru_ctx",
        "mlp_ctx",
    ],
)
def test_student_policy_shapes_and_auxiliary_head(arch_type: str):
    model = StudentPolicyNet(
        arch_type=arch_type,
        hidden_dim=32,
        num_layers=2,
        num_heads=4,
        dropout=0.0,
    )
    x_zone = torch.randn(2, 4, 3, 10)
    x_ahu = torch.randn(2, 4, 2, 13)
    x_plant = torch.randn(2, 4, 1, 11)
    mask = torch.ones(2, 4, 3, dtype=torch.bool)
    mask[0, :2] = False

    cont_pred, disc_logits, next_zone_temp = model(x_zone, x_ahu, x_plant, mask)
    assert cont_pred.shape == (2, 2 * 3 + 3 * 2 + 3)
    assert disc_logits.shape == (2, 3)
    assert next_zone_temp.shape == (2, 3)
    (
        cont_pred.square().mean()
        + disc_logits.square().mean()
        + next_zone_temp.square().mean()
    ).backward()
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )

    model.eval()
    outputs = model(x_zone, x_ahu, x_plant, mask)
    assert len(outputs) == 2
    assert all(torch.isfinite(output).all() for output in outputs)


@pytest.mark.parametrize(
    "arch_type",
    [
        "attention",
        "attention_pe",
        "attention_pe_ctx",
        "gru",
        "mlp",
        "gru_ctx",
        "mlp_ctx",
    ],
)
def test_student_policy_handles_fully_padded_history_without_nan(
    arch_type: str,
):
    model = StudentPolicyNet(
        arch_type=arch_type,
        hidden_dim=32,
        num_layers=1,
        num_heads=4,
        dropout=0.0,
    ).eval()
    inputs = (
        torch.zeros(1, 2, 3, 10),
        torch.zeros(1, 2, 2, 13),
        torch.zeros(1, 2, 1, 11),
        torch.zeros(1, 2, 3, dtype=torch.bool),
    )

    outputs = model(*inputs)

    assert all(torch.isfinite(output).all() for output in outputs)


@pytest.mark.parametrize(
    "arch_type", ["gru_ctx", "mlp_ctx", "attention_pe_ctx"]
)
def test_context_architectures_exchange_information_between_entities(
    arch_type: str,
):
    model = StudentPolicyNet(
        arch_type=arch_type,
        hidden_dim=8,
        num_layers=2,
        num_heads=2,
        dropout=0.0,
    ).eval()
    with torch.no_grad():
        model.context_projection.weight.fill_(1.0)
        model.context_projection.bias.zero_()

    tokens = torch.zeros(1, 2, 4, 8)
    valid = torch.ones(1, 2, 4, dtype=torch.bool)
    changed_tokens = tokens.clone()
    changed_tokens[:, :, 2] = 1.0

    baseline = model._add_cross_entity_context(tokens, valid, zones=2, ahus=1)
    changed = model._add_cross_entity_context(
        changed_tokens, valid, zones=2, ahus=1
    )

    assert not torch.equal(baseline[:, :, :2], changed[:, :, :2])


def test_context_pooling_ignores_masked_entities():
    model = StudentPolicyNet(
        arch_type="mlp_ctx",
        hidden_dim=8,
        num_layers=1,
        num_heads=2,
        dropout=0.0,
    ).eval()
    tokens = torch.zeros(1, 2, 4, 8)
    valid = torch.ones(1, 2, 4, dtype=torch.bool)
    valid[:, :, 2] = False
    changed_tokens = tokens.clone()
    changed_tokens[:, :, 2] = 100.0

    baseline = model._add_cross_entity_context(tokens, valid, zones=2, ahus=1)
    changed = model._add_cross_entity_context(
        changed_tokens, valid, zones=2, ahus=1
    )

    assert torch.equal(baseline[:, :, :2], changed[:, :, :2])


def test_gru_ctx_uses_configured_layers_and_ignores_left_padding_values():
    model = StudentPolicyNet(
        arch_type="gru_ctx",
        hidden_dim=8,
        num_layers=3,
        num_heads=2,
        dropout=0.0,
    ).eval()
    tokens = torch.randn(1, 3, 4, 8)
    valid = torch.ones(1, 3, 4, dtype=torch.bool)
    valid[:, 0] = False
    changed_tokens = tokens.clone()
    changed_tokens[:, 0] = 100.0

    baseline = model._run_stacked_gru(tokens, valid)
    changed = model._run_stacked_gru(changed_tokens, valid)

    assert len(model.gru_cells) == 3
    assert torch.allclose(baseline, changed)


@pytest.mark.parametrize("arch_type", ["attention_pe", "attention_pe_ctx"])
def test_attention_pe_uses_configured_history_and_rejects_longer_inputs(
    arch_type: str,
):
    model = StudentPolicyNet(
        arch_type=arch_type,
        hidden_dim=8,
        num_layers=1,
        num_heads=2,
        dropout=0.0,
        max_history=4,
    )
    assert model.temporal_pos_embedding.shape == (1, 4, 1, 8)

    longer_history = (
        torch.zeros(1, 5, 2, 10),
        torch.zeros(1, 5, 1, 13),
        torch.zeros(1, 5, 1, 11),
        torch.ones(1, 5, 2, dtype=torch.bool),
    )
    with pytest.raises(ValueError, match="exceeds configured max_history"):
        model(*longer_history)
