"""host.export / host.impl_key: the host's slot selection when one is registered, the installed
entry points otherwise; and InstalledDefaults.parser for a host without its own parser."""
from __future__ import annotations

import pytest

from nam_heads.sdk import host
from nam_heads.sdk.parser import Parser


@pytest.fixture(autouse=True)
def _restore():
    before = host._resolver
    yield
    host.set_export_resolver(before)


def test_the_installed_defaults_answer():
    host.set_export_resolver(host.InstalledDefaults())  # what answers when no host registered one
    assert host.impl_key("affordance") == "nam_heads.impls.affordance.default"
    assert host.impl_key("nlp") == "nam_heads.impls.nlp.rule"
    countries = host.export("nlp", "countries")
    assert callable(countries)


def test_an_undeclared_export_gives_the_default_or_raises():
    assert host.export("nlp", "no_such_export", "dflt") == "dflt"
    with pytest.raises(host.ExportUnavailable):
        host.export("nlp", "no_such_export")


def test_an_uninstalled_selection_raises():
    host.set_export_resolver(host.InstalledDefaults({"affordance": "nonexistent"}))
    with pytest.raises(host.ExportUnavailable):
        host.impl_key("affordance")


def test_a_registered_resolver_answers_instead():
    class Fixed(host.ExportResolver):
        def export(self, slot, name, default=host.MISSING):
            return (slot, name)

        def impl_key(self, slot):
            return f"fixed:{slot}"

    host.set_export_resolver(Fixed())
    assert host.export("entity", "anything") == ("entity", "anything")
    assert host.impl_key("context") == "fixed:context"
    host.set_export_resolver(host.InstalledDefaults())
    assert host.impl_key("affordance") == "nam_heads.impls.affordance.default"


def test_installed_defaults_build_the_nlp_parser():
    p = host.InstalledDefaults().parser()
    assert isinstance(p, Parser)
    assert type(p).__module__ == "nam_heads.impls.nlp.rule.head"
