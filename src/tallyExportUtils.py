import pandas as pd
import xml.etree.ElementTree as ET
from loggingUtils import setupLogging, logEvent
import os

logger = setupLogging(".\export.log", "ExportLogger")


class CExportTally:
    """
    Handles exporting Tally data to Excel/XML
    """

    @staticmethod
    def MSaveToExcel(df: pd.DataFrame, 
                    exportPathExcel: str,
                    intIsCleaned: int = 0
                    ):
        """
        Saves a DataFrame to an Excel file.

        Inputs:
            df: DataFrame to be saved
            exportPathExcel: Path where Excel file should be saved
        """
        try:
            absoluteExportPathExcel = os.path.abspath(exportPathExcel)
            df.to_excel(absoluteExportPathExcel, index=False)
            if intIsCleaned == 1:
                logEvent(logger, f"Excel saved successfully: {absoluteExportPathExcel}", "info")
        except Exception as e:
            logEvent(logger, f"Error saving Excel: {absoluteExportPathExcel} - {str(e)}", "error")


    @staticmethod
    def MSaveToXML(xmlData: ET.Element, 
                exportPathXml: str,
                intIsCleaned: int = 0,
                lsTransactionId: list = []):
        """
        Saves XML data to a file.

        Inputs:
            xmlData: XML ElementTree object
            exportPathXml: Path where XML file should be saved
        """
        try:
            absoluteExportPathXML = os.path.abspath(exportPathXml)
            tree = ET.ElementTree(xmlData)
            tree.write(absoluteExportPathXML, encoding="utf-8", xml_declaration=True)
            if intIsCleaned == 1:
                logEvent(logger, f"XML saved successfully: {absoluteExportPathXML}", "info")
        except Exception as e:
            logEvent(logger, f"Error saving XML: {absoluteExportPathXML} - {str(e)}", "error")

