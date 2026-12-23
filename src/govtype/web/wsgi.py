"""Production entry point: ``gunicorn govtype.web.wsgi:app``."""

from govtype.web import create_app

app = create_app()
