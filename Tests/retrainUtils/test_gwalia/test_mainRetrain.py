import os
import sys
import unittest
import shutil
import joblib
import pandas as pd
import numpy as np

sys.path.append(r"src")

STR_DESCRIPTION_COLUMN ="Narration"
STR_PREDICTED_COLUMN = "Predicted"

from retrainModel import mainRetrain
from loggingUtils import setupLogging, logEvent
from embeddingsUtils import COpenAIEmbedding

# Initialize logger
strLogFilePath = r".\logs\test_main_retrain.log"
os.makedirs(os.path.dirname(strLogFilePath), exist_ok=True)
logger = setupLogging(strLogFilePath, "TestMainRetrainLogger")


class TestMainRetrain(unittest.IsolatedAsyncioTestCase):
    """
    Unit test class for verifying mainRetrain functionality:
    - Runs model retraining on test data
    - Uses saved model and encoder to predict output
    - Compares predictions with expected results in a reference Excel file
    """

    def setUp(self):
        """
        Prepare required paths, create folders, and clean old references if any.
        """
        self.strCompanyName = "test_gwalia"
        self.strBankKey = "BOB"
        self.strDataDir = rf".\data\{self.strCompanyName}\{self.strBankKey}\initial_training_files"
        self.strRetrainDataDir = rf".\data\{self.strCompanyName}\{self.strBankKey}\retrain_files" # Directory for saving retrain data
        self.strModelsDir = r"tests/reference"
        self.strEncoderDir = r"tests/reference"
        self.strInputExcelPath = r"Tests\test_gwalia_Unittest.xlsx"
        self.strExpectedDir = r"Tests/Input"
        self.strOutputExcelPath = r"Tests/reference/predictions.xlsx"
        self.bDebugMode = True
        self.bTestMode = True
        self.intEmbeddingSize = 1536  # used by COpenAIEmbedding

        logEvent(logger, "[TestSetup] Initializing test environment...", "info")

        # Clean and recreate output directory
        if os.path.exists(self.strModelsDir):
            logEvent(logger, f"[TestSetup] Deleting existing reference directory: {self.strModelsDir}", "info")
            shutil.rmtree(self.strModelsDir)
        os.makedirs(self.strModelsDir)
        os.makedirs(self.strEncoderDir, exist_ok=True)

        logEvent(logger, f"[TestSetup] Company: {self.strCompanyName}", "info")
        logEvent(logger, f"[TestSetup] Bank: {self.strBankKey}", "info")
        logEvent(logger, f"[TestSetup] Initial Data Dir: {self.strDataDir}", "info")
        logEvent(logger, f"[TestSetup] Retrain Data Dir: {self.strRetrainDataDir}", "info")
        logEvent(logger, f"[TestSetup] Debug Mode: {self.bDebugMode}", "info")
        logEvent(logger, f"[TestSetup] Test Mode: {self.bTestMode}", "info")

    def tearDown(self):
        """
        Final step after test.
        """
        logEvent(logger, "[TestTeardown] Test completed.", "info")

    async def test_main_retrain_in_test_mode(self):
        """
        End-to-end test:
        - Trains a model
        - Loads model and encoder
        - Embeds narration column
        - Predicts labels
        - Compares output with expected reference
        """
        try:
            await mainRetrain(
                strCompanyName=self.strCompanyName,
                strBankKey=self.strBankKey,
                strDataDir=self.strDataDir,
                strRetrainDataDir=self.strRetrainDataDir,
                strModelsDir=self.strModelsDir,
                strEncoderDir=self.strEncoderDir,
                strEmbeddingDir=None,
                bLedgerEmbeddings=0,
                bTest=self.bTestMode,
                bDebug=self.bDebugMode
            )
            logEvent(logger, "[TestResult] mainRetrain executed successfully in test mode.", "info")

        except Exception as e:
            logEvent(logger, f"[TestResult] mainRetrain failed: {e}", "error")
            self.fail(f"mainRetrain raised an exception: {e}")

        # Step 1: Load the most recent model and encoder
        listReferenceFiles = os.listdir(self.strModelsDir)
        strModelFile = sorted([f for f in listReferenceFiles if f.startswith("rf_model_")], reverse=True)[0]
        strEncoderFile = sorted([f for f in listReferenceFiles if f.startswith("rf_encoder_")], reverse=True)[0]

        strModelPath = os.path.join(self.strModelsDir, strModelFile)
        strEncoderPath = os.path.join(self.strModelsDir, strEncoderFile)

        logEvent(logger, f"[PostPredict] Loading model: {strModelPath}", "info")
        logEvent(logger, f"[PostPredict] Loading encoder: {strEncoderPath}", "info")

        model = joblib.load(strModelPath)
        encoder = joblib.load(strEncoderPath)

        # Step 2: Load input Excel and extract NARRATION column
        dfInput = pd.read_excel(self.strInputExcelPath, skiprows=9, skipfooter=2)
        assert STR_DESCRIPTION_COLUMN in dfInput.columns, f"{STR_DESCRIPTION_COLUMN} column is required in the input file."

        dfInput[STR_DESCRIPTION_COLUMN] = dfInput[STR_DESCRIPTION_COLUMN].astype(str)

        # Step 3: Generate embeddings
        embedder = COpenAIEmbedding(intDimesionSize=self.intEmbeddingSize)
        dfEmbeddings = await embedder.MGetEmbeddingsForSeries(dfInput[STR_DESCRIPTION_COLUMN])

        if dfEmbeddings.empty:
            logEvent(logger, "[PostPredict] Embedding failed. No predictions made.", "error")
            self.fail("Failed to embed input NARRATION data.")

        # Step 4: Predict and decode
        arrTestX = dfEmbeddings.values.astype(np.float32)
        arrPredicted = model.predict(arrTestX)
        arrPredictedLabels = encoder.inverse_transform(arrPredicted)

        dfInput[STR_PREDICTED_COLUMN] = arrPredictedLabels
        dfOutput = dfInput[[STR_DESCRIPTION_COLUMN, STR_PREDICTED_COLUMN]]
        dfOutput.to_excel(self.strOutputExcelPath, index=False)

        logEvent(logger, f"[PostPredict] Predictions saved to: {self.strOutputExcelPath}", "info")

        # Step 5: Load expected Excel file from Tests/Input
        listExpectedFiles = [f for f in os.listdir(self.strExpectedDir) if f.endswith(".xlsx")]
        assert listExpectedFiles, f"No .xlsx files found in {self.strExpectedDir}"

        strExpectedPath = os.path.join(self.strExpectedDir, listExpectedFiles[0])
        dfExpectedOutput = pd.read_excel(strExpectedPath)
        dfOutputPredicted = pd.read_excel(self.strOutputExcelPath)

        # Sort and reset index before comparing
        dfExpectedSorted = dfExpectedOutput.sort_values(by=[STR_DESCRIPTION_COLUMN, STR_PREDICTED_COLUMN]).reset_index(drop=True)
        dfOutputSorted = dfOutputPredicted.sort_values(by=[STR_DESCRIPTION_COLUMN, STR_PREDICTED_COLUMN]).reset_index(drop=True)

        if dfExpectedSorted.equals(dfOutputSorted):
            logEvent(logger, "[PostCompare] Prediction output matches expected output.", "info")
        else:
            logEvent(logger, "[PostCompare] Prediction output does NOT match expected output.", "error")
            logEvent(logger, f"[PostCompare] Expected:\n{dfExpectedSorted.head()}", "info")
            logEvent(logger, f"[PostCompare] Got:\n{dfOutputSorted.head()}", "info")
            self.fail("Predictions do not match expected output.")


if __name__ == "__main__":
    unittest.main()
