import re

_END = r"(?=\s|$|[,\.;:\)\]\}\!?])"


def _c(pattern: str) -> re.Pattern:
    """Compile a case-insensitive regex."""
    return re.compile(pattern, re.IGNORECASE)


abbreviations_it = [
    # --- Courtesy / correspondence
    (_c(r"\bspett\.?\s*(?:le\.?)?" + _END), "spettabile"),
    (_c(r"\begr\.?" + _END), "egregio"),
    (_c(r"\bgent\.?\s*mo\.?" + _END), "gentilissimo"),
    (_c(r"\bgent\.?\s*ma\.?" + _END), "gentilissima"),
    (_c(r"\bill\.?\s*mo\.?" + _END), "illustrissimo"),
    (_c(r"\bill\.?\s*ma\.?" + _END), "illustrissima"),
    (_c(r"\batt\.?" + _END), "attenzione"),
    (_c(r"\bc\.?\s*a\.?" + _END), "cortese attenzione"),  # often "alla c.a."
    # --- People / titles / professions
    (_c(r"\bsig\.?\s*ra\.?" + _END), "signora"),
    (_c(r"\bsig\.?\s*na\.?" + _END), "signorina"),
    (_c(r"\bsig\.?" + _END), "signor"),
    (_c(r"\bsigg\.?" + _END), "signori"),
    # Longer forms must come before their prefixes (e.g. "dott.ssa" and "dott. comm." before "dott.")
    (_c(r"\bdott\.?\s*ssa\.?" + _END), "dottoressa"),
    (_c(r"\bdott\.?\s*comm\.?" + _END), "dottore commercialista"),
    (_c(r"\bdott\.?" + _END), "dottore"),
    (_c(r"\bprof\.?\s*ssa\.?" + _END), "professoressa"),
    (_c(r"\bprof\.?" + _END), "professore"),
    (_c(r"\bing\.?" + _END), "ingegnere"),
    (_c(r"\barch\.?" + _END), "architetto"),
    (_c(r"\bavv\.?" + _END), "avvocato"),
    (_c(r"\bgeom\.?" + _END), "geometra"),
    (_c(r"\brag\.?" + _END), "ragioniere"),
    (_c(r"\bcomm\.?" + _END), "commercialista"),
    # --- Generic shorthand / Latin-ish
    (_c(r"\becc\.?" + _END), "eccetera"),
    (_c(r"\betc\.?" + _END), "eccetera"),
    (_c(r"\bp\.?\s*es\.?" + _END), "per esempio"),
    (_c(r"\bad\.?\s*es\.?" + _END), "ad esempio"),
    (_c(r"\bes\.?" + _END), "per esempio"),
    (_c(r"\bcioe\.?" + _END), "cioè"),
    (_c(r"\boss\.?" + _END), "ossia"),
    (_c(r"\bcfr\.?" + _END), "confronta"),
    (_c(r"\bvd\.?" + _END), "vedi"),
    (_c(r"\bvv\.?" + _END), "vedi"),
    # --- Document structure / references (useful for academic text)
    (_c(r"\bfig\.?" + _END), "figura"),
    (_c(r"\btab\.?" + _END), "tabella"),
    (_c(r"\beq\.?" + _END), "equazione"),
    (_c(r"\bsez\.?" + _END), "sezione"),
    (_c(r"\bsec\.?" + _END), "sezione"),
    (_c(r"\bcap\.?" + _END), "capitolo"),
    (_c(r"\bpar\.?" + _END), "paragrafo"),
    (_c(r"\bapp\.?" + _END), "appendice"),
    (_c(r"\bpagg\.?" + _END), "pagine"),
    (_c(r"\bpag\.?" + _END), "pagina"),
    # --- Identifiers / contact / numbering
    (_c(r"\btel\.?" + _END), "telefono"),
    (_c(r"\bcell\.?" + _END), "cellulare"),
    (_c(r"\bint\.?" + _END), "interno"),
    (_c(r"\bn\.?" + _END), "numero"),
    (_c(r"\bnn\.?" + _END), "numeri"),
    (_c(r"\bnr\.?" + _END), "numero"),
    (_c(r"\bcod\.?\s*fisc\.?" + _END), "codice fiscale"),
    (_c(r"\bc\.?\s*f\.?" + _END), "codice fiscale"),
    (_c(r"\bp\.?\s*iva\.?" + _END), "partita iva"),
    (_c(r"\bpiva\b" + _END), "partita iva"),
    # --- Dates / formal ref (common in letters)
    (_c(r"\bu\.?\s*s\.?" + _END), "ultimo scorso"),
    (_c(r"\bp\.?\s*v\.?" + _END), "prossimo venturo"),
    # --- Company legal forms (common in names)
    (_c(r"\bs\.?\s*p\.?\s*a\.?" + _END), "società per azioni"),
    (_c(r"\bs\.?\s*r\.?\s*l\.?" + _END), "società a responsabilità limitata"),
    (_c(r"\bs\.?\s*n\.?\s*c\.?" + _END), "società in nome collettivo"),
    (_c(r"\bs\.?\s*a\.?\s*s\.?" + _END), "società in accomandita semplice"),
    (_c(r"\bcoop\.?" + _END), "cooperativa"),
    (_c(r"\bonlus\b" + _END), "organizzazione non lucrativa di utilità sociale"),
    # --- Months (common in dates)
    (_c(r"\bgen\.?" + _END), "gennaio"),
    (_c(r"\bfeb\.?" + _END), "febbraio"),
    (_c(r"\bmar\.?" + _END), "marzo"),
    (_c(r"\bapr\.?" + _END), "aprile"),
    (_c(r"\bmag\.?" + _END), "maggio"),
    (_c(r"\bgiu\.?" + _END), "giugno"),
    (_c(r"\blug\.?" + _END), "luglio"),
    (_c(r"\bago\.?" + _END), "agosto"),
    (_c(r"\bset\.?" + _END), "settembre"),
    (_c(r"\bott\.?" + _END), "ottobre"),
    (_c(r"\bnov\.?" + _END), "novembre"),
    (_c(r"\bdic\.?" + _END), "dicembre"),
    # --- Web/contact tokens (optional but often helpful in prompts)
    (_c(r"\be-?mail\b" + _END), "email"),
    (_c(r"\bwww\.?" + _END), "doppia vu doppia vu doppia vu"),
]

# More aggressive abbreviations
abbreviations_it_aggressive = [
    # Address components
    (_c(r"\bv\.?\s*le\.?" + _END), "viale"),  # v.le
    (_c(r"\bp\.?\s*za\.?" + _END), "piazza"),  # p.za
    (_c(r"\bp\.?\s*zza\.?" + _END), "piazza"),  # p.zza
    (_c(r"\bp\.?\s*le\.?" + _END), "piazzale"),  # p.le
    (_c(r"\bc\.?\s*so\.?" + _END), "corso"),  # c.so
    # Saints: expand "S." to "san" only when followed by a capitalized token
    # (helps avoid matching "s." in arbitrary contexts).
    (_c(r"\bs\.(?=\s+[A-ZÀ-ÖØ-Ý])"), "san"),
    (_c(r"\bs\.\s*maria\b"), "santa maria"),
]

abbreviations_it_all = abbreviations_it + abbreviations_it_aggressive
