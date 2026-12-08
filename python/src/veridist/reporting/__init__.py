"""Explicit-locale presentation adapters for structured Veridist results.

Every renderer here is closed-catalog: it escapes all untrusted text, emits
machine-readable facts as data attributes bound to a fixed key schema, and
selects language and text direction only from an explicit
:class:`~veridist.reporting.exponential.ReportLocale` value -- never from the
caller's environment, locale settings or content sniffing.
:mod:`veridist.reporting.exponential` renders the exponential MLE vertical's
HTML report, including the right-to-left Persian layout with isolated
left-to-right runs for machine values.

Example::

    >>> from veridist.reporting import ReportLocale
    >>> ReportLocale.FA.value
    'fa'
"""

from veridist.reporting.exponential import ReportLocale, render_exponential_report

__all__ = ["ReportLocale", "render_exponential_report"]
