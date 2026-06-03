import os
import sys
import asyncio
import shutil
import unittest
import logging
from openpyxl import load_workbook
from typing import List
from ensure import ensure_annotations

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from scripts.app import app  # Assuming 'app' is a function to run the application

logger = logging.getLogger(__name__)


class TestFinancialAppFunctionality(unittest.IsolatedAsyncioTestCase):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        self.logger: logging.Logger = logging.getLogger(__name__)
        logging.basicConfig(level=logging.DEBUG, format="%(asctime)s | %(levelname)s | %(message)s", stream=sys.stdout)
        self.logger.info("Logger initialized.")
        
        self.input_directory: str = r"tests/input"
        self.reference_directory: str = r"tests/reference"
        self.company: str = "airen_construction"
        self.bank: str = "boi_1"
        self.test_data_filepath: str = r"tests/airen_construction_pvt_ltd_25_dec_to_2_jan.xls"
        self.debug: bool = True
        self.test: bool = True

        self.logger.info(f"Input Directory: {self.input_directory}")
        self.logger.info(f"Reference Directory: {self.reference_directory}")
        self.logger.info(f"Company: {self.company}")
        self.logger.info(f"Bank: {self.bank}")
        self.logger.info(f"Test Data Filepath: {self.test_data_filepath}")
        self.logger.info(f"Debug Mode: {self.debug}")
        self.logger.info(f"Test Mode: {self.test}")

    def setUp(self) -> None:
        self.logger.info("Setting up test environment...")
        # Define the reference folder path
        self.reference_folder_path = r"Tests\Reference"
        
        # Remove the reference folder if it exists and recreate it
        if os.path.exists(self.reference_folder_path):
            self.logger.info(f"Deleting existing reference folder: {self.reference_folder_path}")
            shutil.rmtree(self.reference_folder_path)  # Deletes the folder and all its contents
        
        os.makedirs(self.reference_folder_path)  # Recreate the folder
        self.logger.info(f"Reference folder recreated at: {self.reference_folder_path}")

    def tearDown(self) -> None:
        self.logger.info("Tearing down test environment...")

    async def test_application_in_test_mode_and_compare_files(self) -> None:
        """Test the application function with test mode enabled and compare output file to reference file."""
        input_files: List[str] = os.listdir(self.input_directory)
        
        self.assertEqual(len(input_files), 1, "There should be exactly one file in the input directory")
        
        input_filename: str = input_files[0]
        
        input_filepath: str = os.path.join(self.input_directory, input_filename)
        self.logger.info(f"Running the application on input file: {input_filepath}")

        
        output_filepath = await app(
            strCompanyName="airen_construction",
            strBankName="boi_1",
            strNewDataFilePath=r"Tests\AIREN CONSTRUCTION PVT. LTD. 25 dec to 2 jan.xls",
            bDebug=True,
            bTest=True
        )

        self.logger.info("Application executed successfully.")

        reference_files: List[str] = os.listdir(self.reference_directory)

        self.assertEqual(len(reference_files), 1, "There should be exactly one file in the reference directory")
        
        reference_filename: str = reference_files[0]
        reference_filepath: str = os.path.join(self.reference_directory, reference_filename)
        
        self.assertTrue(os.path.exists(reference_filepath), f"Reference file '{reference_filename}' does not exist")
        
        self.logger.info("Comparing output and reference files...")
        self.compare_excel_files(input_filepath, output_filepath)



    def compare_excel_files(self, reference_filepath: str, output_filepath: str) -> None:
        """Helper method to compare two Excel files."""
        workbook_reference = load_workbook(reference_filepath)
        workbook_output = load_workbook(output_filepath)

        # Check if sheet names match
        self.assertEqual(workbook_reference.sheetnames, workbook_output.sheetnames, "Sheet names do not match.")
        
        identical = True
        
        for sheet_reference, sheet_output in zip(workbook_reference.sheetnames, workbook_output.sheetnames):
            worksheet_reference = workbook_reference[sheet_reference]
            worksheet_output = workbook_output[sheet_output]

            # Check if row count and column count match
            self.assertEqual(worksheet_reference.max_row, worksheet_output.max_row, f"Row count mismatch in sheet: {sheet_reference}")
            self.assertEqual(worksheet_reference.max_column, worksheet_output.max_column, f"Column count mismatch in sheet: {sheet_reference}")

            for row in range(1, worksheet_reference.max_row + 1):
                for column in range(1, worksheet_reference.max_column + 1):
                    cell_reference = worksheet_reference.cell(row=row, column=column)
                    cell_output = worksheet_output.cell(row=row, column=column)

                    # Explicitly compare cell values (stripping whitespace)
                    val_ref = str(cell_reference.value).strip() if cell_reference.value else ''
                    val_out = str(cell_output.value).strip() if cell_output.value else ''
                    
                    if val_ref != val_out:
                        self.logger.warning(f"Difference in sheet '{sheet_reference}' at ({row}, {column}): {val_ref} != {val_out}")
                        identical = False

            # Output the result
            if identical:
                self.logger.info("Excel files are identical.")
            else:
                self.fail("Excel files have differences.")


        
        if identical:
            self.logger.info("Excel files are identical.")
        else:
            self.fail("Excel files have differences.")

if __name__ == "__main__":
    unittest.main()
