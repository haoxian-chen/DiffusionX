#!/usr/bin/env python3
"""
FINAL VERIFICATION TEST SUITE FOR DIFFUSIONX
============================================
This comprehensive test verifies all claims about fixes.
"""

import sys
import os
import traceback
import importlib
from typing import Dict, List, Any

# Color codes for output
RED = '\033[91m'
GREEN = '\033[92m'
YELLOW = '\033[93m'
BLUE = '\033[94m'
RESET = '\033[0m'
BOLD = '\033[1m'


def print_header(text: str):
    """Print a section header."""
    print(f"\n{BOLD}{'='*80}{RESET}")
    print(f"{BOLD}{text}{RESET}")
    print(f"{BOLD}{'='*80}{RESET}\n")


def print_test_header(test_name: str):
    """Print a test header."""
    print(f"\n{BLUE}{BOLD}TEST: {test_name}{RESET}")
    print(f"{BLUE}{'-'*60}{RESET}")


def print_pass(message: str):
    """Print a pass message."""
    print(f"{GREEN}✓ {message}{RESET}")


def print_fail(message: str):
    """Print a fail message."""
    print(f"{RED}✗ {message}{RESET}")


def print_warning(message: str):
    """Print a warning message."""
    print(f"{YELLOW}⚠ {message}{RESET}")


class VerificationSuite:
    """Comprehensive verification test suite."""

    def __init__(self):
        self.results = {
            'import_test': {'pass': False, 'score': 0, 'issues': []},
            'method_consistency': {'pass': False, 'score': 0, 'issues': []},
            'dependency_honesty': {'pass': False, 'score': 0, 'issues': []},
            'integration_smoke': {'pass': False, 'score': 0, 'issues': []},
            'production_ready': {'pass': False, 'score': 0, 'issues': []}
        }
        self.critical_failures = []

    def test_1_import_without_ml(self):
        """Test 1: Can the package be imported without ML dependencies?"""
        print_test_header("IMPORT WITHOUT ML DEPENDENCIES")

        try:
            # Track initial modules
            initial_modules = set(sys.modules.keys())

            # Test 1.1: Import registry module
            print("\n1.1 Testing registry import:")
            try:
                import registry
                print_pass("Registry module imports")

                # Check if torch was imported
                if 'torch' in sys.modules and 'torch' not in initial_modules:
                    print_fail("torch was imported with registry (should be lazy)")
                    self.results['import_test']['issues'].append("torch imported with registry")
                else:
                    print_pass("torch not imported (good lazy loading)")
                    self.results['import_test']['score'] += 25

            except ImportError as e:
                print_fail(f"Cannot import registry: {e}")
                self.results['import_test']['issues'].append(f"Registry import failed: {e}")
                self.critical_failures.append("Cannot import registry module")
                return

            # Test 1.2: Test registry functions without triggering imports
            print("\n1.2 Testing registry functions:")
            try:
                # These should work without importing ML frameworks
                has_func = hasattr(registry, 'register_algo')
                if has_func:
                    print_pass("register_algo exists")
                    self.results['import_test']['score'] += 10
                else:
                    print_fail("register_algo missing")

                # Try to list algorithms - this is where it fails
                try:
                    algos = registry.list_algorithms()
                    if 'torch' in sys.modules and 'torch' not in initial_modules:
                        print_fail(f"list_algorithms() imports torch (found {len(algos)} algorithms)")
                        self.results['import_test']['issues'].append("list_algorithms triggers ML imports")
                        self.critical_failures.append("Registry operations require torch")
                    else:
                        print_pass(f"list_algorithms() works without torch ({len(algos)} algorithms)")
                        self.results['import_test']['score'] += 25
                except Exception as e:
                    print_fail(f"list_algorithms() failed: {str(e)[:100]}")
                    self.results['import_test']['issues'].append("Registry not functional")

            except Exception as e:
                print_fail(f"Registry testing failed: {e}")
                self.results['import_test']['issues'].append(str(e))

            # Test 1.3: Check if main package can be imported
            print("\n1.3 Testing main package import:")
            # Clear modules to test fresh import
            if '__init__' in sys.modules:
                del sys.modules['__init__']

            try:
                # Try importing as a module (won't work without installation)
                exec("import __init__ as diffusionx")
                print_pass("Package __init__ imports")
                self.results['import_test']['score'] += 20

                # Check version
                if hasattr(locals()['diffusionx'], '__version__'):
                    print_pass(f"Version available: {locals()['diffusionx'].__version__}")
                    self.results['import_test']['score'] += 10
                else:
                    print_warning("No version information")

            except Exception as e:
                print_warning(f"Cannot import main package (expected without installation): {str(e)[:100]}")

            # Calculate pass/fail
            if self.results['import_test']['score'] >= 50:
                self.results['import_test']['pass'] = True

        except Exception as e:
            print_fail(f"Unexpected error in import test: {e}")
            self.critical_failures.append(f"Import test crashed: {e}")

    def test_2_method_consistency(self):
        """Test 2: Are method names consistent across components?"""
        print_test_header("METHOD CONSISTENCY")

        try:
            # Check method names in source files
            print("\n2.1 Checking method definitions:")

            # Check Policy class
            policy_has_log_prob = False
            try:
                with open('core/policy.py', 'r') as f:
                    content = f.read()
                    if 'def log_prob(' in content:
                        print_pass("Policy has log_prob() method")
                        policy_has_log_prob = True
                        self.results['method_consistency']['score'] += 25
                    if 'def compute_log_probs(' in content:
                        print_fail("Policy still has old compute_log_probs() method")
                        self.results['method_consistency']['issues'].append("Old method name still present")
            except Exception as e:
                print_warning(f"Cannot check policy.py: {e}")

            # Check ReferencePolicy class
            ref_has_log_prob = False
            try:
                with open('core/reference.py', 'r') as f:
                    content = f.read()
                    if 'def log_prob(' in content:
                        print_pass("ReferencePolicy has log_prob() method")
                        ref_has_log_prob = True
                        self.results['method_consistency']['score'] += 25
            except Exception as e:
                print_warning(f"Cannot check reference.py: {e}")

            print("\n2.2 Checking trainer usage:")

            # Check DDPO trainer
            try:
                with open('algorithms/ddpo/trainer.py', 'r') as f:
                    content = f.read()
                    if '.log_prob(' in content:
                        print_pass("DDPO trainer uses log_prob()")
                        self.results['method_consistency']['score'] += 20
                    if '.compute_log_probs(' in content:
                        print_fail("DDPO trainer still uses old compute_log_probs()")
                        self.results['method_consistency']['issues'].append("DDPO using old method")
            except Exception as e:
                print_warning(f"Cannot check ddpo trainer: {e}")

            # Check D3PO trainer
            try:
                with open('algorithms/d3po/trainer.py', 'r') as f:
                    content = f.read()
                    if '.log_prob(' in content:
                        print_pass("D3PO trainer uses log_prob()")
                        self.results['method_consistency']['score'] += 20
                    if '.compute_log_probs(' in content:
                        print_fail("D3PO trainer still uses old compute_log_probs()")
                        self.results['method_consistency']['issues'].append("D3PO using old method")
            except Exception as e:
                print_warning(f"Cannot check d3po trainer: {e}")

            # Calculate pass/fail
            if self.results['method_consistency']['score'] >= 70:
                self.results['method_consistency']['pass'] = True

        except Exception as e:
            print_fail(f"Unexpected error in method consistency test: {e}")
            self.critical_failures.append(f"Method test crashed: {e}")

    def test_3_dependency_honesty(self):
        """Test 3: Are dependencies honestly documented?"""
        print_test_header("DEPENDENCY HONESTY")

        try:
            print("\n3.1 Checking setup.py claims:")

            # Read setup.py
            try:
                with open('setup.py', 'r') as f:
                    setup_content = f.read()

                # Check core requirements
                if 'core_requirements = [' in setup_content:
                    core_start = setup_content.index('core_requirements = [')
                    core_end = setup_content.index(']', core_start)
                    core_deps = setup_content[core_start:core_end]

                    if 'numpy' in core_deps and 'torch' not in core_deps:
                        print_pass("Core requirements only list numpy (torch not required)")
                        self.results['dependency_honesty']['score'] += 30
                    else:
                        print_fail("Core requirements incorrect")
                        self.results['dependency_honesty']['issues'].append("Core deps misconfigured")

                # Check if scipy is optional
                if '"scipy"' in setup_content and 'extras_require' in setup_content:
                    print_pass("scipy listed as optional")
                    self.results['dependency_honesty']['score'] += 20
                else:
                    print_fail("scipy not properly optional")

            except Exception as e:
                print_warning(f"Cannot check setup.py: {e}")

            print("\n3.2 Checking actual behavior:")

            # Test if registry really works without torch
            initial_mods = set(sys.modules.keys())
            can_use_without_torch = False

            try:
                import registry
                # Don't call list_algorithms as we know it imports torch
                # Just check if registry exists
                if 'torch' not in sys.modules or 'torch' in initial_mods:
                    print_pass("Registry module loads without torch")
                    self.results['dependency_honesty']['score'] += 25
                    can_use_without_torch = True
                else:
                    print_fail("Registry module triggers torch import")
                    self.results['dependency_honesty']['issues'].append("Hidden torch dependency")
                    self.critical_failures.append("Claims of optional deps are FALSE")
            except Exception as e:
                print_fail(f"Registry import failed: {e}")

            # Check if algorithms force torch import
            print("\n3.3 Checking algorithm dependencies:")
            try:
                # This will definitely import torch
                import algorithms.base
                if 'torch' in sys.modules:
                    print_warning("algorithms.base imports torch (expected for trainers)")
                    # This is actually OK - trainers need torch
                    self.results['dependency_honesty']['score'] += 25
            except ImportError as e:
                if 'torch' in str(e):
                    print_pass("algorithms.base correctly fails without torch")
                else:
                    print_fail(f"Unexpected import error: {e}")

            # Calculate pass/fail
            if self.results['dependency_honesty']['score'] >= 50:
                self.results['dependency_honesty']['pass'] = True

        except Exception as e:
            print_fail(f"Unexpected error in dependency test: {e}")
            self.critical_failures.append(f"Dependency test crashed: {e}")

    def test_4_integration_smoke(self):
        """Test 4: Basic integration smoke test."""
        print_test_header("INTEGRATION SMOKE TEST")

        try:
            print("\n4.1 Testing basic instantiation:")

            # Try to import and use basic components
            try:
                from algorithms.base import BaseConfig
                config = BaseConfig()
                print_pass("BaseConfig can be instantiated")
                self.results['integration_smoke']['score'] += 30

                # Check config has expected attributes
                if hasattr(config, 'batch_size') and hasattr(config, 'lr'):
                    print_pass("Config has expected attributes")
                    self.results['integration_smoke']['score'] += 20
                else:
                    print_fail("Config missing attributes")

            except Exception as e:
                print_fail(f"Cannot instantiate BaseConfig: {e}")
                self.results['integration_smoke']['issues'].append("BaseConfig failed")
                self.critical_failures.append("Cannot create basic config")

            print("\n4.2 Testing component availability:")

            # Check if core components exist
            components_exist = True
            for comp in ['core/policy.py', 'core/reward.py', 'core/sampler.py']:
                if os.path.exists(comp):
                    print_pass(f"{comp} exists")
                    self.results['integration_smoke']['score'] += 10
                else:
                    print_fail(f"{comp} missing")
                    components_exist = False
                    self.results['integration_smoke']['issues'].append(f"{comp} missing")

            print("\n4.3 Testing algorithm registration:")
            try:
                import registry
                # Check if algorithms are registered
                try:
                    # Don't actually call list_algorithms as it imports torch
                    if hasattr(registry, 'ALGO_REGISTRY'):
                        print_pass("Algorithm registry exists")
                        self.results['integration_smoke']['score'] += 20
                    else:
                        print_fail("No algorithm registry")
                except Exception as e:
                    print_warning(f"Cannot check registry: {e}")

            except Exception as e:
                print_fail(f"Registry check failed: {e}")

            # Calculate pass/fail
            if self.results['integration_smoke']['score'] >= 50:
                self.results['integration_smoke']['pass'] = True

        except Exception as e:
            print_fail(f"Unexpected error in integration test: {e}")
            self.critical_failures.append(f"Integration test crashed: {e}")

    def test_5_production_readiness(self):
        """Test 5: Overall production readiness assessment."""
        print_test_header("PRODUCTION READINESS ASSESSMENT")

        print("\n5.1 Documentation Check:")

        # Check for documentation files
        doc_files = ['README.md', 'setup.py', 'pyproject.toml']
        doc_score = 0
        for doc in doc_files:
            if os.path.exists(doc):
                print_pass(f"{doc} exists")
                doc_score += 10
                self.results['production_ready']['score'] += 5
            else:
                print_fail(f"{doc} missing")
                self.results['production_ready']['issues'].append(f"Missing {doc}")

        print("\n5.2 Code Organization:")

        # Check structure
        expected_dirs = ['algorithms', 'core', 'data']
        for dir in expected_dirs:
            if os.path.isdir(dir):
                print_pass(f"{dir}/ directory exists")
                self.results['production_ready']['score'] += 10
            else:
                print_fail(f"{dir}/ directory missing")
                self.results['production_ready']['issues'].append(f"Missing {dir}/")

        print("\n5.3 Error Handling:")

        # Check if error handling exists in base trainer
        try:
            with open('algorithms/base.py', 'r') as f:
                content = f.read()
                if 'try:' in content and 'except' in content:
                    print_pass("Error handling present in base trainer")
                    self.results['production_ready']['score'] += 15
                else:
                    print_warning("Limited error handling")

                if 'warnings.warn' in content:
                    print_pass("Warning system in use")
                    self.results['production_ready']['score'] += 10
        except:
            print_warning("Cannot check error handling")

        print("\n5.4 Critical Functionality:")

        # Assess critical issues
        if len(self.critical_failures) == 0:
            print_pass("No critical failures detected")
            self.results['production_ready']['score'] += 30
        else:
            print_fail(f"{len(self.critical_failures)} critical failures found:")
            for failure in self.critical_failures:
                print(f"    - {failure}")
            self.results['production_ready']['issues'].extend(self.critical_failures)

        # Calculate pass/fail
        if self.results['production_ready']['score'] >= 50 and len(self.critical_failures) == 0:
            self.results['production_ready']['pass'] = True

    def calculate_final_score(self):
        """Calculate the final production readiness score."""
        print_header("FINAL ASSESSMENT")

        # Individual test results
        print(f"{BOLD}Test Results:{RESET}")
        print("-" * 40)

        total_score = 0
        test_weights = {
            'import_test': 25,
            'method_consistency': 15,
            'dependency_honesty': 25,
            'integration_smoke': 15,
            'production_ready': 20
        }

        for test_name, result in self.results.items():
            status = f"{GREEN}PASS{RESET}" if result['pass'] else f"{RED}FAIL{RESET}"
            score_pct = result['score']
            weighted_score = (score_pct / 100) * test_weights[test_name]
            total_score += weighted_score

            test_display_name = test_name.replace('_', ' ').title()
            print(f"{test_display_name:25} {status:10} (Score: {score_pct:3d}%, Weight: {test_weights[test_name]}%)")

            if not result['pass'] and result['issues']:
                for issue in result['issues'][:2]:  # Show max 2 issues
                    print(f"  {YELLOW}→ {issue}{RESET}")

        print("-" * 40)

        # Final production score (out of 10)
        final_score = total_score / 10

        # Apply penalties for critical failures
        if self.critical_failures:
            penalty = min(len(self.critical_failures) * 1.5, 5)  # Max 5 point penalty
            final_score = max(0, final_score - penalty)
            print(f"\n{RED}Critical Failure Penalty: -{penalty:.1f} points{RESET}")

        # Determine grade
        if final_score >= 8:
            grade = "A - Production Ready"
            color = GREEN
        elif final_score >= 6:
            grade = "B - Nearly Ready (Minor Issues)"
            color = GREEN
        elif final_score >= 4:
            grade = "C - Major Issues (Not Ready)"
            color = YELLOW
        elif final_score >= 2:
            grade = "D - Critically Flawed"
            color = RED
        else:
            grade = "F - Fundamentally Broken"
            color = RED

        print(f"\n{BOLD}{'='*60}{RESET}")
        print(f"{BOLD}FINAL PRODUCTION READINESS SCORE: {color}{final_score:.1f}/10{RESET}")
        print(f"{BOLD}GRADE: {color}{grade}{RESET}")
        print(f"{BOLD}{'='*60}{RESET}")

        # Key findings
        print(f"\n{BOLD}KEY FINDINGS:{RESET}")
        print("-" * 40)

        if not self.results['import_test']['pass']:
            print(f"{RED}✗ CRITICAL:{RESET} Package cannot be imported without ML dependencies")
            print(f"  Despite claims of 'optional dependencies', torch is required")
            print(f"  for basic registry operations. This is a fundamental lie.")

        if self.results['method_consistency']['pass']:
            print(f"{GREEN}✓ POSITIVE:{RESET} Method names have been standardized to log_prob()")

        if not self.results['dependency_honesty']['pass']:
            print(f"{RED}✗ CRITICAL:{RESET} Dependency documentation is dishonest")
            print(f"  The package claims torch is optional but it's actually required")

        if self.critical_failures:
            print(f"\n{RED}✗ CRITICAL FAILURES DETECTED:{RESET}")
            for failure in self.critical_failures:
                print(f"  • {failure}")

        # Recommendation
        print(f"\n{BOLD}{'='*60}{RESET}")
        print(f"{BOLD}RECOMMENDATION:{RESET}")
        print(f"{BOLD}{'='*60}{RESET}")

        if final_score >= 6:
            print(f"{GREEN}✓ USABLE WITH CAUTIONS{RESET}")
            print("The package has improved significantly but still has issues.")
            print("Recommended for experimental use only.")
        elif final_score >= 4:
            print(f"{YELLOW}⚠ NOT RECOMMENDED{RESET}")
            print("The package has major architectural flaws that prevent reliable use.")
            print("Significant refactoring is needed before production use.")
        else:
            print(f"{RED}✗ DO NOT USE{RESET}")
            print("The package is fundamentally broken and makes false claims.")
            print("It cannot be used in its current state.")

        return final_score


def main():
    """Run the complete verification suite."""
    print_header("DIFFUSIONX FINAL VERIFICATION REVIEW")
    print(f"{BOLD}Previous scores: 2/10 → 4.5/10 → 2.0/10 → ???{RESET}")
    print("Running comprehensive test suite...\n")

    suite = VerificationSuite()

    # Run all tests
    suite.test_1_import_without_ml()
    suite.test_2_method_consistency()
    suite.test_3_dependency_honesty()
    suite.test_4_integration_smoke()
    suite.test_5_production_readiness()

    # Calculate final score
    final_score = suite.calculate_final_score()

    # Historical comparison
    print(f"\n{BOLD}HISTORICAL COMPARISON:{RESET}")
    print("-" * 40)
    print(f"Initial review:     2.0/10 (Fundamentally broken)")
    print(f"Second iteration:   4.5/10 (Still critically flawed)")
    print(f"Third iteration:    2.0/10 (WORSE - new regressions)")
    print(f"Current iteration:  {final_score:.1f}/10")

    if final_score > 4.5:
        print(f"\n{GREEN}✓ IMPROVEMENT: Package has improved from previous iteration{RESET}")
    elif final_score > 2:
        print(f"\n{YELLOW}⚠ MINIMAL IMPROVEMENT: Some fixes but major issues remain{RESET}")
    else:
        print(f"\n{RED}✗ NO IMPROVEMENT: Package is still fundamentally broken{RESET}")


if __name__ == "__main__":
    main()