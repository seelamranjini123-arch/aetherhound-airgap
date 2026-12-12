
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)
from reportlab.lib.units import inch
from datetime import datetime
from database import get_history


def generate_incident_report(output_path="aetherhound_incident_report.pdf"):

    records = get_history()

    suspicious_records = [
        record for record in records
        if record[3] == "SUSPICIOUS"
    ]

    document = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        alignment=TA_CENTER,
        textColor=colors.darkblue,
        fontSize=20,
        spaceAfter=15
    )

    subtitle_style = ParagraphStyle(
        "Subtitle",
        parent=styles["Normal"],
        alignment=TA_CENTER,
        fontSize=10,
        textColor=colors.grey
    )

    elements = []

    elements.append(
        Paragraph("AETHERHOUND SECURITY REPORT", title_style)
    )

    elements.append(
        Paragraph(
            "RF and Acoustic Signal Anomaly Detection",
            subtitle_style
        )
    )

    elements.append(Spacer(1, 25))

    elements.append(
        Paragraph("<b>Report Information</b>", styles["Heading2"])
    )

    report_data = [
        ["Report Generated", datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
        ["Total Detection Records", str(len(records))],
        ["Suspicious Records", str(len(suspicious_records))],
        ["Normal Records", str(len(records) - len(suspicious_records))]
    ]

    report_table = Table(
        report_data,
        colWidths=[2.5 * inch, 3.5 * inch]
    )

    report_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.lightgrey),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
    ]))

    elements.append(report_table)
    elements.append(Spacer(1, 25))

    elements.append(
        Paragraph("<b>Suspicious Detection Details</b>", styles["Heading2"])
    )

    if suspicious_records:

        for record in suspicious_records:

            incident_id = record[0]
            timestamp = record[1]
            source = record[2]
            status = record[3]
            score = record[4]
            feature = record[5]

            elements.append(
                Paragraph(
                    f"<b>Incident ID:</b> AH-{incident_id:04d}",
                    styles["Normal"]
                )
            )

            incident_data = [
                ["Timestamp", timestamp],
                ["Signal Source", source],
                ["Detection Status", status],
                ["Anomaly Score", str(score)],
                ["Main Feature", feature]
            ]

            incident_table = Table(
                incident_data,
                colWidths=[2 * inch, 4 * inch]
            )

            incident_table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (0, -1), colors.lightgrey),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("PADDING", (0, 0), (-1, -1), 7),
                ("VALIGN", (0, 0), (-1, -1), "TOP")
            ]))

            elements.append(incident_table)
            elements.append(Spacer(1, 15))

    else:

        elements.append(
            Paragraph(
                "No suspicious detections were found in the database.",
                styles["Normal"]
            )
        )

    elements.append(Spacer(1, 20))

    elements.append(
        Paragraph("<b>Recommended Security Actions</b>", styles["Heading2"])
    )

    recommendations = [
        "1. Review the suspicious signal and its extracted features.",
        "2. Compare the result with a known normal baseline.",
        "3. Investigate the signal source and surrounding environment.",
        "4. Preserve relevant evidence for further analysis.",
        "5. Escalate confirmed security incidents to the security team."
    ]

    for recommendation in recommendations:

        elements.append(
            Paragraph(recommendation, styles["Normal"])
        )

        elements.append(Spacer(1, 6))

    elements.append(Spacer(1, 20))

    elements.append(
        Paragraph(
            "<b>Important Note:</b> An anomaly detection result is "
            "an indication of unusual signal behavior, not proof of "
            "a covert channel or confirmed security incident. "
            "Further investigation is required.",
            styles["Normal"]
        )
    )

    document.build(elements)

    return output_path


if __name__ == "__main__":

    report_file = generate_incident_report()

    print("Incident report generated successfully.")
    print("File:", report_file)
