from setuptools import setup, find_packages

setup(
    name="ai-agent-infra",
    version="0.1.0",
    description="Production-grade agentic AI workflow system",
    author="Ashutosh Naveen",
    author_email="ashuth9211@gmail.com",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.10",
    install_requires=[
        "fastapi>=0.104.0",
        "uvicorn>=0.24.0",
        "pydantic>=2.5.0",
        "httpx>=0.25.0",
        "ollama>=0.3.0",
        "chromadb>=0.4.22",
        "pyyaml>=6.0.1",
        "jinja2>=3.1.2",
        "numpy>=1.24.0",
        "structlog>=23.2.0",
        "prometheus-client>=0.19.0",
    ],
)
