"""Generates demo_docs/security-policy.pdf (2 pages, fictional). Needs: pip install fpdf2"""
from fpdf import FPDF

PAGES = [
    ("Northwind Labs: Information Security Policy",
     ["Fictional demo document. All rules are invented for this demo.",
      "1. Passwords and multi-factor authentication",
      "All company accounts must use multi-factor authentication. Passwords must be at least 14 characters long "
      "and be stored only in the company password manager. Reusing a password between work and private accounts is forbidden. "
      "Passwords are changed only after a suspected compromise, not on a fixed schedule.",
      "2. Data classification",
      "Company data is classified as Public, Internal, Confidential or Restricted. Customer personal data is always Confidential. "
      "Restricted data, such as encryption keys and payroll files, may be accessed only by named people and must never be sent by email.",
      "3. Devices",
      "Disk encryption and automatic screen lock after 5 minutes are mandatory on all company laptops."]),
    ("Incident reporting",
     ["4. Reporting a security incident",
      "Any suspected security incident, including phishing that was clicked, a lost device or an exposed secret, must be reported "
      "to security@northwind.example or in the #security-incidents channel within 1 hour of discovery. "
      "Do not delete the evidence and do not try to investigate on your own.",
      "5. Incident severity",
      "The security team classifies incidents as Low, Medium, High or Critical. For Critical incidents the CTO is informed within 30 minutes "
      "and affected customers within 72 hours as required by law.",
      "6. Third-party tools",
      "New SaaS tools that process Confidential data require a security review by the security team before the first use. "
      "The review normally takes 5 working days."]),
]

pdf = FPDF()
pdf.set_auto_page_break(auto=True, margin=15)
for title, paras in PAGES:
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.multi_cell(0, 10, title, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    for p in paras:
        bold = p[:2] in {f"{i}." for i in range(1, 10)}
        pdf.set_font("Helvetica", "B" if bold else "", 12 if not bold else 13)
        pdf.multi_cell(0, 7, p, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1)
pdf.output("demo_docs/security-policy.pdf")
