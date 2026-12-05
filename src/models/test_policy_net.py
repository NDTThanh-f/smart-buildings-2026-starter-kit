import pytest

torch = pytest.importorskip("torch")

from src.models.policy_net import StudentPolicyNet


@pytest.mark.parametrize("arch_type", ["attention", "gru", "mlp"])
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


def test_attention_handles_fully_padded_history_without_nan():
    model = StudentPolicyNet(
        hidden_dim=32, num_layers=1, num_heads=4, dropout=0.0
    ).eval()
    inputs = (
        torch.zeros(1, 2, 3, 10),
        torch.zeros(1, 2, 2, 13),
        torch.zeros(1, 2, 1, 11),
        torch.zeros(1, 2, 3, dtype=torch.bool),
    )

    outputs = model(*inputs)

    assert all(torch.isfinite(output).all() for output in outputs)
