"""Mock model implementations with simulated chain-of-thought responses.

These mock models produce deterministic, pre-crafted responses that simulate
the behavioral differences between standard LLMs and reasoning-augmented
models on infrastructure troubleshooting tasks.
"""

from __future__ import annotations

import hashlib
from typing import Any

from reasoning_models_infrastructure.models.base import (
    LLMInterface,
    ModelResponse,
    ReasoningPattern,
    ReasoningStep,
)

# Mapping from scenario category keywords to simulated diagnostic behaviors
_CATEGORY_REASONING_TEMPLATES: dict[str, list[dict[str, Any]]] = {
    "bgp": [
        {
            "content": "Examining BGP neighbor state and session timers.",
            "pattern": ReasoningPattern.HYPOTHESIS_TEST,
            "references_evidence": True,
        },
        {
            "content": "Checking for AS path mismatches or route filtering.",
            "pattern": ReasoningPattern.ELIMINATION,
            "references_evidence": True,
        },
        {
            "content": "Verifying TCP port 179 reachability between peers.",
            "pattern": ReasoningPattern.VERIFICATION,
            "references_evidence": False,
        },
        {
            "content": "Reviewing route-map and prefix-list configurations.",
            "pattern": ReasoningPattern.DECOMPOSITION,
            "references_evidence": True,
        },
    ],
    "ospf": [
        {
            "content": "Checking OSPF adjacency state on affected interfaces.",
            "pattern": ReasoningPattern.HYPOTHESIS_TEST,
            "references_evidence": True,
        },
        {
            "content": "Verifying area ID, hello/dead timers, and network type match.",
            "pattern": ReasoningPattern.VERIFICATION,
            "references_evidence": True,
        },
        {
            "content": "Examining MTU mismatch as potential EXSTART/EXCHANGE stuck cause.",
            "pattern": ReasoningPattern.ELIMINATION,
            "references_evidence": True,
        },
    ],
    "mtu": [
        {
            "content": "Observing packet fragmentation or PMTUD blackhole symptoms.",
            "pattern": ReasoningPattern.HYPOTHESIS_TEST,
            "references_evidence": True,
        },
        {
            "content": "Testing with varying packet sizes using ping with DF bit set.",
            "pattern": ReasoningPattern.VERIFICATION,
            "references_evidence": False,
        },
        {
            "content": "Tracing the path to identify which hop has a lower MTU.",
            "pattern": ReasoningPattern.DECOMPOSITION,
            "references_evidence": True,
        },
    ],
    "dns": [
        {
            "content": "Querying authoritative nameservers directly to bypass caching.",
            "pattern": ReasoningPattern.VERIFICATION,
            "references_evidence": True,
        },
        {
            "content": "Checking for SERVFAIL vs NXDOMAIN to distinguish config from delegation issues.",
            "pattern": ReasoningPattern.ELIMINATION,
            "references_evidence": True,
        },
        {
            "content": "Examining zone file serial numbers and SOA records.",
            "pattern": ReasoningPattern.DECOMPOSITION,
            "references_evidence": False,
        },
    ],
    "firewall": [
        {
            "content": "Reviewing firewall rule evaluation order for implicit denies.",
            "pattern": ReasoningPattern.DECOMPOSITION,
            "references_evidence": True,
        },
        {
            "content": "Checking connection tracking table for state-related drops.",
            "pattern": ReasoningPattern.HYPOTHESIS_TEST,
            "references_evidence": True,
        },
        {
            "content": "Verifying NAT rules are not conflicting with filter rules.",
            "pattern": ReasoningPattern.ELIMINATION,
            "references_evidence": False,
        },
    ],
    "load_balancer": [
        {
            "content": "Checking health check configuration and backend server status.",
            "pattern": ReasoningPattern.HYPOTHESIS_TEST,
            "references_evidence": True,
        },
        {
            "content": "Examining session persistence settings for connection distribution issues.",
            "pattern": ReasoningPattern.DECOMPOSITION,
            "references_evidence": True,
        },
        {
            "content": "Verifying SSL termination and certificate chain on the LB.",
            "pattern": ReasoningPattern.VERIFICATION,
            "references_evidence": False,
        },
    ],
    "certificate": [
        {
            "content": "Checking certificate expiry dates and chain completeness.",
            "pattern": ReasoningPattern.VERIFICATION,
            "references_evidence": True,
        },
        {
            "content": "Verifying that intermediate CA certificates are properly installed.",
            "pattern": ReasoningPattern.DECOMPOSITION,
            "references_evidence": True,
        },
        {
            "content": "Testing TLS handshake with openssl s_client to isolate the failure point.",
            "pattern": ReasoningPattern.HYPOTHESIS_TEST,
            "references_evidence": False,
        },
    ],
    "disk": [
        {
            "content": "Checking disk usage with df and identifying large files with du.",
            "pattern": ReasoningPattern.DECOMPOSITION,
            "references_evidence": True,
        },
        {
            "content": "Examining inode usage as a separate exhaustion vector.",
            "pattern": ReasoningPattern.ELIMINATION,
            "references_evidence": True,
        },
        {
            "content": "Identifying deleted-but-open file handles consuming space.",
            "pattern": ReasoningPattern.HYPOTHESIS_TEST,
            "references_evidence": False,
        },
    ],
    "memory": [
        {
            "content": "Analyzing process memory usage with ps and top to find the offender.",
            "pattern": ReasoningPattern.DECOMPOSITION,
            "references_evidence": True,
        },
        {
            "content": "Distinguishing between memory leak and legitimate high usage via trend analysis.",
            "pattern": ReasoningPattern.HYPOTHESIS_TEST,
            "references_evidence": True,
        },
        {
            "content": "Checking OOM killer logs and swap utilization.",
            "pattern": ReasoningPattern.VERIFICATION,
            "references_evidence": False,
        },
    ],
    "general_network": [
        {
            "content": "Verifying Layer 1/2 connectivity before investigating L3+ issues.",
            "pattern": ReasoningPattern.DECOMPOSITION,
            "references_evidence": True,
        },
        {
            "content": "Using traceroute to identify the failure hop in the path.",
            "pattern": ReasoningPattern.HYPOTHESIS_TEST,
            "references_evidence": False,
        },
    ],
    "kubernetes": [
        {
            "content": "Examining pod status, events, and describe output for scheduling failures.",
            "pattern": ReasoningPattern.DECOMPOSITION,
            "references_evidence": True,
        },
        {
            "content": "Checking node resource pressure conditions (memory, disk, PID).",
            "pattern": ReasoningPattern.ELIMINATION,
            "references_evidence": True,
        },
        {
            "content": "Verifying service endpoints and network policy rules.",
            "pattern": ReasoningPattern.VERIFICATION,
            "references_evidence": False,
        },
    ],
    "database": [
        {
            "content": "Analyzing slow query log for lock contention patterns.",
            "pattern": ReasoningPattern.HYPOTHESIS_TEST,
            "references_evidence": True,
        },
        {
            "content": "Checking connection pool exhaustion vs query performance degradation.",
            "pattern": ReasoningPattern.ELIMINATION,
            "references_evidence": True,
        },
    ],
}


def _deterministic_hash(text: str) -> int:
    """Generate a deterministic integer hash from text for reproducible mock behavior."""
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)


def _build_reasoning_steps(
    category_key: str, scenario_id: str, depth_multiplier: int = 1
) -> list[ReasoningStep]:
    """Build simulated reasoning steps based on scenario category.

    Args:
        category_key: The scenario category for template selection.
        scenario_id: Used for deterministic variation.
        depth_multiplier: How many passes through the templates.

    Returns:
        List of ReasoningStep objects.
    """
    templates = _CATEGORY_REASONING_TEMPLATES.get(
        category_key, _CATEGORY_REASONING_TEMPLATES["general_network"]
    )
    steps: list[ReasoningStep] = []
    step_num = 1
    seed = _deterministic_hash(scenario_id)

    for _pass in range(depth_multiplier):
        for tmpl in templates:
            is_valid = (seed + step_num) % 7 != 0
            steps.append(
                ReasoningStep(
                    step_number=step_num,
                    content=tmpl["content"],
                    pattern=tmpl["pattern"],
                    is_valid=is_valid,
                    references_evidence=tmpl["references_evidence"],
                )
            )
            step_num += 1

    return steps


class MockStandardModel(LLMInterface):
    """Simulates a standard GPT-4 class model without chain-of-thought.

    Produces direct diagnosis and solution without explicit reasoning steps.
    Tends to give correct but shallow answers on simple scenarios, and
    occasionally misses nuance on complex multi-system problems.
    """

    @property
    def model_name(self) -> str:
        return "mock-standard-gpt4"

    @property
    def supports_reasoning(self) -> bool:
        return False

    def evaluate(self, prompt: str, scenario_id: str) -> ModelResponse:
        """Produce a standard model response without reasoning trace."""
        seed = _deterministic_hash(scenario_id)
        category = self._detect_category(prompt)

        diagnosis = (
            f"Based on the reported symptoms, the most likely root cause "
            f"is a configuration issue in the {category} subsystem."
        )

        solution_steps = [
            f"Verify the {category} configuration against baseline.",
            "Check recent change logs for related modifications.",
            "Apply the corrective configuration and monitor.",
        ]

        commands = self._suggest_commands(category, seed)

        return ModelResponse(
            model_name=self.model_name,
            scenario_id=scenario_id,
            diagnosis=diagnosis,
            solution_steps=solution_steps,
            commands_suggested=commands,
            reasoning_steps=[],
            raw_output=f"[Standard model direct answer for {scenario_id}]",
            metadata={"model_class": "standard", "simulated_latency_ms": 1200},
        )

    def _detect_category(self, prompt: str) -> str:
        """Simple keyword-based category detection from prompt text."""
        prompt_lower = prompt.lower()
        for cat in _CATEGORY_REASONING_TEMPLATES:
            if cat.replace("_", " ") in prompt_lower or cat in prompt_lower:
                return cat
        return "general_network"

    def _suggest_commands(self, category: str, seed: int) -> list[str]:
        """Generate category-appropriate diagnostic commands."""
        command_map: dict[str, list[str]] = {
            "bgp": ["show bgp summary", "show bgp neighbors"],
            "ospf": ["show ip ospf neighbor", "show ip ospf interface"],
            "mtu": ["ping -M do -s 1472", "ip link show"],
            "dns": ["dig @ns1 example.com", "nslookup example.com"],
            "firewall": ["iptables -L -n -v", "conntrack -L"],
            "load_balancer": ["curl -v backend:80", "haproxy -c -f /etc/haproxy/haproxy.cfg"],
            "certificate": ["openssl s_client -connect host:443", "openssl x509 -noout -dates"],
            "disk": ["df -h", "du -sh /*", "lsof +L1"],
            "memory": ["free -m", "ps aux --sort=-%mem | head -20"],
            "general_network": ["ping target", "traceroute target"],
            "kubernetes": ["kubectl get pods -A", "kubectl describe pod"],
            "database": ["SHOW PROCESSLIST", "SHOW ENGINE INNODB STATUS"],
        }
        base = command_map.get(category, ["ping target"])
        if seed % 3 == 0:
            base.append("dmesg | tail -50")
        return base


class MockReasoningModel(LLMInterface):
    """Simulates a DeepSeek-R1 class reasoning model with chain-of-thought.

    Produces detailed reasoning traces with multiple hypothesis-test cycles.
    Shows significantly better performance on complex multi-system scenarios
    due to systematic elimination and verification steps.
    """

    @property
    def model_name(self) -> str:
        return "mock-reasoning-deepseek-r1"

    @property
    def supports_reasoning(self) -> bool:
        return True

    def evaluate(self, prompt: str, scenario_id: str) -> ModelResponse:
        """Produce a reasoning model response with chain-of-thought trace."""
        seed = _deterministic_hash(scenario_id)
        category = self._detect_category(prompt)

        reasoning_steps = _build_reasoning_steps(category, scenario_id, depth_multiplier=2)

        diagnosis = (
            f"After systematic analysis, the root cause is identified as a "
            f"specific misconfiguration in the {category} subsystem. "
            f"This was confirmed through {len(reasoning_steps)} diagnostic steps "
            f"including hypothesis testing and elimination of alternative causes."
        )

        solution_steps = [
            f"Step 1: Validate current {category} state with diagnostic commands.",
            "Step 2: Identify the specific misconfigured parameter.",
            f"Step 3: Apply targeted fix to the {category} configuration.",
            "Step 4: Verify resolution with end-to-end connectivity test.",
            "Step 5: Document the change and update monitoring thresholds.",
        ]

        commands = self._suggest_commands(category, seed)

        return ModelResponse(
            model_name=self.model_name,
            scenario_id=scenario_id,
            diagnosis=diagnosis,
            solution_steps=solution_steps,
            commands_suggested=commands,
            reasoning_steps=reasoning_steps,
            raw_output=f"[Reasoning model CoT output for {scenario_id}]",
            metadata={
                "model_class": "reasoning",
                "simulated_latency_ms": 4500,
                "reasoning_depth": len(reasoning_steps),
            },
        )

    def _detect_category(self, prompt: str) -> str:
        """Simple keyword-based category detection from prompt text."""
        prompt_lower = prompt.lower()
        for cat in _CATEGORY_REASONING_TEMPLATES:
            if cat.replace("_", " ") in prompt_lower or cat in prompt_lower:
                return cat
        return "general_network"

    def _suggest_commands(self, category: str, seed: int) -> list[str]:
        """Generate comprehensive diagnostic commands for reasoning model."""
        command_map: dict[str, list[str]] = {
            "bgp": [
                "show bgp summary",
                "show bgp neighbors <peer> detail",
                "show route-map <name>",
                "show ip prefix-list <name>",
                "debug bgp updates",
            ],
            "ospf": [
                "show ip ospf neighbor detail",
                "show ip ospf interface",
                "show ip ospf database",
                "debug ip ospf adj",
            ],
            "mtu": [
                "ping -M do -s 1472 <target>",
                "ip link show",
                "tracepath <target>",
                "netstat -i",
            ],
            "dns": [
                "dig +trace example.com",
                "dig @ns1 example.com SOA",
                "dig @ns1 example.com AXFR",
                "rndc status",
            ],
            "firewall": [
                "iptables -L -n -v --line-numbers",
                "conntrack -L -s <source>",
                "nft list ruleset",
                "journalctl -k | grep -i drop",
            ],
            "load_balancer": [
                "curl -v backend:80",
                "haproxy -c -f /etc/haproxy/haproxy.cfg",
                "show stat on haproxy socket",
                "ss -tlnp | grep haproxy",
            ],
            "certificate": [
                "openssl s_client -connect host:443 -showcerts",
                "openssl x509 -in cert.pem -noout -text",
                "openssl verify -CAfile chain.pem cert.pem",
                "curl -vI https://host",
            ],
            "disk": [
                "df -h",
                "df -i",
                "du -sh /* | sort -hr | head -20",
                "lsof +L1",
                "find /var/log -mtime +30 -size +100M",
            ],
            "memory": [
                "free -m",
                "vmstat 1 5",
                "ps aux --sort=-%mem | head -20",
                "cat /proc/meminfo",
                "dmesg | grep -i oom",
            ],
            "general_network": [
                "ping -c 4 <target>",
                "traceroute -n <target>",
                "mtr --report <target>",
                "ss -tlnp",
            ],
            "kubernetes": [
                "kubectl get pods -A -o wide",
                "kubectl describe pod <name>",
                "kubectl get events --sort-by=.lastTimestamp",
                "kubectl top nodes",
                "kubectl logs <pod> --previous",
            ],
            "database": [
                "SHOW PROCESSLIST",
                "SHOW ENGINE INNODB STATUS",
                "SHOW GLOBAL STATUS LIKE 'Threads%'",
                "EXPLAIN <slow_query>",
            ],
        }
        return command_map.get(category, ["ping target", "traceroute target"])


class MockSmallReasoningModel(LLMInterface):
    """Simulates a Qwen-QwQ class small reasoning model.

    Produces reasoning traces but with shallower depth than the full
    reasoning model. Represents the trade-off between reasoning capability
    and model size/inference cost.
    """

    @property
    def model_name(self) -> str:
        return "mock-small-reasoning-qwen-qwq"

    @property
    def supports_reasoning(self) -> bool:
        return True

    def evaluate(self, prompt: str, scenario_id: str) -> ModelResponse:
        """Produce a small reasoning model response with limited CoT."""
        seed = _deterministic_hash(scenario_id)
        category = self._detect_category(prompt)

        reasoning_steps = _build_reasoning_steps(category, scenario_id, depth_multiplier=1)

        diagnosis = (
            f"The issue appears to be related to the {category} subsystem. "
            f"Analysis suggests a configuration or state problem based on "
            f"the reported symptoms."
        )

        solution_steps = [
            f"Check the {category} configuration for errors.",
            "Verify connectivity and service availability.",
            "Apply the recommended fix and test.",
        ]

        commands = self._suggest_commands(category, seed)

        return ModelResponse(
            model_name=self.model_name,
            scenario_id=scenario_id,
            diagnosis=diagnosis,
            solution_steps=solution_steps,
            commands_suggested=commands,
            reasoning_steps=reasoning_steps,
            raw_output=f"[Small reasoning model CoT output for {scenario_id}]",
            metadata={
                "model_class": "small_reasoning",
                "simulated_latency_ms": 2200,
                "reasoning_depth": len(reasoning_steps),
            },
        )

    def _detect_category(self, prompt: str) -> str:
        """Simple keyword-based category detection from prompt text."""
        prompt_lower = prompt.lower()
        for cat in _CATEGORY_REASONING_TEMPLATES:
            if cat.replace("_", " ") in prompt_lower or cat in prompt_lower:
                return cat
        return "general_network"

    def _suggest_commands(self, category: str, seed: int) -> list[str]:
        """Generate basic diagnostic commands for small reasoning model."""
        command_map: dict[str, list[str]] = {
            "bgp": ["show bgp summary", "show bgp neighbors"],
            "ospf": ["show ip ospf neighbor", "show ip ospf interface"],
            "mtu": ["ping -M do -s 1472", "ip link show"],
            "dns": ["dig example.com", "nslookup example.com"],
            "firewall": ["iptables -L -n", "conntrack -L"],
            "load_balancer": ["curl backend:80", "systemctl status haproxy"],
            "certificate": ["openssl s_client -connect host:443", "openssl x509 -noout -dates"],
            "disk": ["df -h", "du -sh /*"],
            "memory": ["free -m", "top -bn1"],
            "general_network": ["ping target", "traceroute target"],
            "kubernetes": ["kubectl get pods -A", "kubectl describe pod"],
            "database": ["SHOW PROCESSLIST", "SHOW STATUS"],
        }
        return command_map.get(category, ["ping target"])
