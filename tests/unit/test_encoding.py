import importlib

import jax.numpy as jnp
import pytest

from base_model.encoding import DEFAULT_TOKEN_MODE, SUPPORTED_TOKEN_MODES, supported_token_modes
from base_model.encoding.encoding import Message_Tokenizer
from base_model.training.train_helpers import TIME_END_I, TIME_START_I


def test_default_token_mode_is_26tok() -> None:
    assert DEFAULT_TOKEN_MODE == "26tok"
    assert supported_token_modes() == SUPPORTED_TOKEN_MODES
    assert "26tok" in supported_token_modes()


def test_training_time_mask_uses_canonical_26tok_bounds() -> None:
    assert Message_Tokenizer.MSG_LEN == 26
    assert (TIME_START_I, TIME_END_I) == (11, 15)
    assert (TIME_START_I, TIME_END_I) == (
        Message_Tokenizer.TIME_START_I,
        Message_Tokenizer.TIME_END_I,
    )


@pytest.mark.parametrize("mode", SUPPORTED_TOKEN_MODES)
def test_special_sentinels_encode_and_decode_for_every_field(mode: str) -> None:
    mod = importlib.import_module(f"base_model.encoding.encoding_{mode}")
    vocab = mod.Vocab()
    specials = (
        (mod.MASK_VAL, mod.Vocab.MASK_TOK),
        (mod.HIDDEN_VAL, mod.Vocab.HIDDEN_TOK),
        (mod.NA_VAL, mod.Vocab.NA_TOK),
        (mod.START_VAL, mod.Vocab.START_TOK),
    )

    for field, (ks, vs) in vocab.ENCODING.items():
        # Both scalar and 1-D vector lookups must map special sentinels to 0..3
        # and decode back to the original sentinel values.
        raw_vec = jnp.array([raw for raw, _ in specials], dtype=jnp.int32)
        tok_vec = jnp.array([tok for _, tok in specials], dtype=jnp.int32)
        assert mod.encode(raw_vec, ks, vs).tolist() == tok_vec.tolist(), (
            f"{mode} field={field} failed vector special encode"
        )
        assert mod.decode(tok_vec, ks, vs).tolist() == raw_vec.tolist(), (
            f"{mode} field={field} failed vector special decode"
        )
        for raw_val, expected_tok in specials:
            tok = int(mod.encode(jnp.int32(raw_val), ks, vs))
            assert tok == expected_tok, (
                f"{mode} field={field} raw={raw_val} -> {tok}, expected {expected_tok}"
            )
            assert int(mod.decode(jnp.int32(tok), ks, vs)) == raw_val

        # Spot-check regular boundary keys (first and last) as well.
        for idx in (4, ks.shape[0] - 1):
            raw_val = int(ks[idx])
            expected_tok = int(vs[idx])
            tok = int(mod.encode(jnp.int32(raw_val), ks, vs))
            assert tok == expected_tok, f"{mode} field={field} regular key {raw_val}"
            assert int(mod.decode(jnp.int32(tok), ks, vs)) == raw_val


@pytest.mark.parametrize("mode", SUPPORTED_TOKEN_MODES)
def test_add_order_na_ref_fields_round_trip(mode: str) -> None:
    mod = importlib.import_module(f"base_model.encoding.encoding_{mode}")
    vocab = mod.Vocab()
    new_len = int(mod.Message_Tokenizer.NEW_MSG_LEN)
    msg_len = int(mod.Message_Tokenizer.MSG_LEN)

    add_msg = jnp.array(
        [
            16113584, 1, 1, 5853200, -31, 4205, 0, 19464, 34200, 4260640,
            mod.NA_VAL, mod.NA_VAL, mod.NA_VAL, mod.NA_VAL,
        ],
        dtype=jnp.int32,
    )
    toks = mod.encode_msg(add_msg, vocab.ENCODING)
    assert toks.shape == (msg_len,)
    assert toks[new_len:].tolist() == [mod.Vocab.NA_TOK] * (msg_len - new_len)

    decoded = mod.decode_msg(toks, vocab.ENCODING)
    assert decoded.tolist() == [
        mod.NA_VAL, 1, 1, mod.NA_VAL, -31, 4205, 0, 19464, 34200, 4260640,
        mod.NA_VAL, mod.NA_VAL, mod.NA_VAL, mod.NA_VAL,
    ]


@pytest.mark.parametrize("mode", SUPPORTED_TOKEN_MODES)
def test_referential_order_and_size_boundaries_round_trip(mode: str) -> None:
    mod = importlib.import_module(f"base_model.encoding.encoding_{mode}")
    vocab = mod.Vocab()

    for size_val in (0, 1, 99, 100, 101, 5555, 9999):
        cancel_msg = jnp.array(
            [
                42, 3, 0, 100000, 0, size_val, 12, 345678901, 40000, 123456789,
                -5, size_val, 39999, 987654321,
            ],
            dtype=jnp.int32,
        )
        toks = mod.encode_msg(cancel_msg, vocab.ENCODING)
        decoded = mod.decode_msg(toks, vocab.ENCODING)
        assert decoded.tolist() == [
            mod.NA_VAL, 3, 0, mod.NA_VAL, 0, size_val, 12, 345678901,
            40000, 123456789, -5, size_val, 39999, 987654321,
        ]
