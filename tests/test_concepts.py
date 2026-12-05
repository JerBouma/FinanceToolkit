"""Checks on financetoolkit/concepts.yaml, the concept pages of the documentation."""

import ast
import pathlib
import re

import yaml

PACKAGE = pathlib.Path(__file__).resolve().parents[1] / "financetoolkit"
CONCEPTS = yaml.safe_load((PACKAGE / "concepts.yaml").read_text())
FIELDS = [
    "title",
    "module",
    "also_known_as",
    "description",
    "example",
    "references",
    "related",
]
MODULES = {
    "toolkit",
    "ratios",
    "models",
    "technicals",
    "performance",
    "risk",
    "econometrics",
    "economics",
    "discovery",
    "fixedincome",
    "options",
    "portfolio",
}
EXPLAINER_SITES = re.compile(
    r"wikipedia|investopedia|stockcharts|chartschool|See definition", re.IGNORECASE
)


def public_methods():
    """Collect the names of every public method defined in a controller."""
    names = set()
    for path in PACKAGE.rglob("*_controller.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
                names.add(node.name)
    return names


def test_concept_fields():
    for key, concept in CONCEPTS.items():
        assert list(concept) == FIELDS, key
        assert concept["module"] in MODULES, key
        assert isinstance(concept["also_known_as"], list), key
        assert concept["description"].strip(), key
        assert 1 <= len(concept["references"]) <= 5, key


def test_concept_examples_have_their_output():
    for key, concept in CONCEPTS.items():
        example = concept["example"]
        code = re.search(r"```python\n(.*?)```", example, re.S)
        assert code, key
        ast.parse(code.group(1))
        assert 'api_key="FINANCIAL_MODELING_PREP_KEY"' in code.group(
            1
        ) or "Toolkit(" not in code.group(1), key
        table = example.split("Which returns:", 1)[1]
        assert "<<OUTPUT>>" not in table, key
        assert table.strip().startswith("|"), key


def test_concept_related_exist():
    methods = public_methods()
    for key, concept in CONCEPTS.items():
        for name in concept["related"]:
            if name.startswith("concept:"):
                assert name.removeprefix("concept:") in CONCEPTS, (key, name)
            else:
                assert name in methods, (key, name)


def test_concept_references_are_original_sources():
    for key, concept in CONCEPTS.items():
        for reference in concept["references"]:
            assert not EXPLAINER_SITES.search(reference), (key, reference)
        assert not EXPLAINER_SITES.search(concept["description"]), key


def test_concept_line_width():
    for number, line in enumerate(
        (PACKAGE / "concepts.yaml").read_text().splitlines(), 1
    ):
        assert len(line) <= 122, number
