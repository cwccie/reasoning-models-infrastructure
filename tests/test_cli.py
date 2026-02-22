"""Tests for the CLI interface."""

from __future__ import annotations

from click.testing import CliRunner

from reasoning_models_infrastructure.cli.main import cli


class TestCLI:
    """Tests for the Click CLI commands."""

    def test_cli_version(self) -> None:
        runner = CliRunner()
        result = runner.invoke(cli, ["--version"])
        assert result.exit_code == 0
        assert "0.1.0" in result.output

    def test_cli_help(self) -> None:
        runner = CliRunner()
        result = runner.invoke(cli, ["--help"])
        assert result.exit_code == 0
        assert "run" in result.output
        assert "analyze" in result.output
        assert "report" in result.output

    def test_run_command(self) -> None:
        runner = CliRunner()
        result = runner.invoke(cli, ["run", "--difficulty", "simple"])
        assert result.exit_code == 0
        assert "scenarios evaluated" in result.output

    def test_analyze_command(self) -> None:
        runner = CliRunner()
        result = runner.invoke(cli, ["analyze"])
        assert result.exit_code == 0
        assert "reasoning steps" in result.output

    def test_report_command(self) -> None:
        runner = CliRunner()
        result = runner.invoke(cli, ["report"])
        assert result.exit_code == 0
        assert "Model Rankings" in result.output

    def test_run_with_category_filter(self) -> None:
        runner = CliRunner()
        result = runner.invoke(cli, ["run", "--category", "bgp"])
        assert result.exit_code == 0
        assert "scenarios evaluated" in result.output

    def test_run_with_output_file(self) -> None:
        runner = CliRunner()
        with runner.isolated_filesystem():
            result = runner.invoke(cli, ["run", "--difficulty", "simple", "--output", "out.json"])
            assert result.exit_code == 0
            assert "Results written to" in result.output
