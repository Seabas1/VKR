"""Тесты CLI (этап 0.3)."""

import pytest

from pipeline.cli import STAGES, build_parser, main


def test_parser_requires_subcommand():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_config_check_ok(capsys):
    code = main(["config-check"])
    out = capsys.readouterr().out
    assert code == 0
    assert "Проверки пройдены" in out
    assert "фрагмент" in out


def test_config_check_bad_config(tmp_path, capsys):
    bad = tmp_path / "bad.yaml"
    bad.write_text("chunking:\n  overlap: 999\n", encoding="utf-8")
    code = main(["config-check", "--config", str(bad)])
    assert code == 1
    assert "ОШИБКА" in capsys.readouterr().err


def test_config_check_missing_file(tmp_path, capsys):
    code = main(["config-check", "--config", str(tmp_path / "no.yaml")])
    assert code == 1
    assert "ОШИБКА" in capsys.readouterr().err


@pytest.mark.parametrize("command", sorted(set(STAGES) - {"prepare", "dataset", "chunk", "index", "retrieve", "ask", "evaluate"}))
def test_unimplemented_commands_report_stage(command, capsys):
    code = main([command])
    err = capsys.readouterr().err
    assert code == 2
    assert f"этап {STAGES[command][0]}" in err
    assert "ROADMAP" in err


def test_all_stages_present():
    """Каждая подкоманда объявлена и привязана к этапу."""
    assert set(STAGES) == {
        "prepare", "chunk", "index", "retrieve", "ask",
        "dataset", "train", "evaluate", "experiments", "serve",
    }