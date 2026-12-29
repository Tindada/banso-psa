"""Selected standard library functions exposed to Monty as host calls."""

import html
from urllib import parse

from pydantic_monty import ExternalModule

EXTERNAL_MODULES = {
    "html": ExternalModule({
        "escape": html.escape,
        "unescape": html.unescape,
    }),
    "urllib": ExternalModule({
        "parse": ExternalModule({
            "quote": parse.quote,
            "quote_plus": parse.quote_plus,
            "unquote": parse.unquote,
            "unquote_plus": parse.unquote_plus,
            "urlencode": parse.urlencode,
            "urljoin": parse.urljoin,
            "urlparse": parse.urlparse,
            "urlsplit": parse.urlsplit,
            "parse_qs": parse.parse_qs,
            "parse_qsl": parse.parse_qsl,
        }),
    }),
}
