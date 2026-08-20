from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader


def load_pdf(pdf_path: str):
    """
    Load a resume PDF and return its pages as
    LangChain Document objects.
    """

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"Resume PDF not found: {pdf_path}"
        )

    loader = PyPDFLoader(str(pdf_path))

    documents = loader.load()

    return documents