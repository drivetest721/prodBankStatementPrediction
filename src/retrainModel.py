import os
import sys
import asyncio
import traceback
sys.path.append(r"src")

# Logging & Config
from loggingUtils import setupLogging, logEvent, getUID
from configUtils import CConfigReader

from database_utils import setUpDatabase, insertData, fetchMetricsForStatement, batch_insert_logs
from dbconfig import get_db_session

# Our re-train manager class (defined in retrainUtils.py)
from retrainUtils import CModelRetrainer

from datetime import datetime
import platform

path = r".\logs\retrain.log"
directory = os.path.dirname(path)
if not os.path.exists(directory):
    os.makedirs(directory)
    
logger = setupLogging(r".\logs\retrain.log", "MainLogger")

STR_MODELS_KEY_NAME = "models"
INT_UID = "UID"
INT_DIMENSION_SIZE = "intDimensionSize"
INT_TREE_SIZE = "intTreeSize"

async def mainRetrain(
    strCompanyName: str,
    strBankKey: str,
    strDataDir: str,
    strRetrainDataDir: str,
    strModelsDir: str,
    strEncoderDir: str,
    strEmbeddingDir: str,
    bLedgerEmbeddings: int = 0,
    bTest: bool = False,
    bDebug: bool = False
) -> None:
    """
    Purpose:
      Orchestrates the entire re-training flow for a given company & bank:
        1) Loads & concatenates .xlsx data from strDataDir
        2) Preprocesses data (async embeddings + label encoding)
        3) Trains a new model (with custom bank-based hyperparams)
        4) Saves the model & encoder with versioning
        5) Updates config with new paths

    Inputs:
      strCompanyName : e.g. "airen_construction"
      strBankKey     : e.g. "Bank of India" or "boi_1"
      strDataDir     : Directory containing training .xlsx
      strModelsDir   : Directory to save the newly trained model
      strEncoderDir  : Directory to save the newly trained encoder
      bDebug         : Debug/verbose logging

    Returns:
      None. Logs success or failure.
    """
    try:
        logEvent(logger, f"Starting re-training for {strCompanyName} - {strBankKey}", "info")
        
        dictConfigCompany = CConfigReader.MSReadConfigCompany()
        # self.dictConfigBankStatements = CConfigReader.MSReadConfigBankStatement()
        dictBankModelInfo = dictConfigCompany[STR_MODELS_KEY_NAME][strCompanyName][strBankKey]
        
        intUserId = dictBankModelInfo[INT_UID]

        getUID(intUserId)
        
        intDimensionSize = dictBankModelInfo[INT_DIMENSION_SIZE]
        intTreeSize = dictBankModelInfo[INT_TREE_SIZE]

        # Create the re-trainer object
        objRetrainer = CModelRetrainer(
            strCompanyName=strCompanyName,
            strBankKey=strBankKey,
            strDataDir=strDataDir,
            strRetrainDataDir=strRetrainDataDir,
            strModelsDir=strModelsDir,
            strEncoderDir=strEncoderDir,
            strEmbeddingDir=strEmbeddingDir,
            intDimensionSize=intDimensionSize,
            intTreeSize=intTreeSize,
            intUserId=intUserId,
            bTest=bTest,
            bDebug=bDebug
        )
        strPrevModelPath = objRetrainer.get_latest_model()
        strPrevEncoderPath = objRetrainer.get_latest_encoder()
        strPrevModelName = os.path.basename(strPrevModelPath)
        strPrevEncoderName = os.path.basename(strPrevEncoderPath)
        # if bLedgerEmbeddings == 1:
        #     try:
        #         logEvent(logger, "[mainRetrain] Master Ledger Embedding Started.", "info")
        #         await objRetrainer.saveLedgersEmbeddings(bDebug=bDebug)
        #         objRetrainer.get_latest_ledger_encoder()
        #     except Exception as e:
        #         logEvent(logger, f"[mainRetrain] Error in saveLedgersEmbeddings: {traceback.format_exc()}", "error")
        
        # Start ledger embedding in parallel if flag is set
        ledgerEmbeddingTask = None
        if bLedgerEmbeddings == 1:
            logEvent(logger, "[mainRetrain] Master Ledger Embedding Started (in parallel).", "info")
            async def process_ledger_embedding():
                try:
                    await objRetrainer.saveLedgersEmbeddings(bDebug=bDebug)
                    objRetrainer.get_latest_ledger_encoder()
                    objRetrainer.get_latest_ledger_embedding_npy()
                    
                except Exception:
                    logEvent(logger, f"[mainRetrain] Error in saveLedgersEmbeddings: {traceback.format_exc()}", "error")

            ledgerEmbeddingTask = asyncio.create_task(process_ledger_embedding())
        
        # 1) Load & Concatenate Data
        dfAllData = objRetrainer.load_and_concat_data()
        if dfAllData.empty:
            logEvent(logger, f"[mainRetrain] No data found in {strDataDir}", "error")
            return

        # 2) Preprocess Data (embeddings + label encode)
        dfX, pdY, labelEnc = await objRetrainer.preprocess_data(dfAllData)
        if dfX.empty or pdY.empty or labelEnc is None:
            logEvent(logger, "[mainRetrain] Preprocessing failed (no data).", "error")
            return

        # 3) Train Model
        model, _ = objRetrainer.train_model(dfX, pdY, labelEnc, bDebug=bDebug)
        if model is None:
            logEvent(logger, "[mainRetrain] Model training failed. Stopping.", "error")
            return

        # 4) Save Model & Encoder
        await objRetrainer.save_model_and_encoder(model, labelEnc)
        
        strNewModelName = objRetrainer.strLatestModelName
        strNewEncoderName = objRetrainer.strLatestEncoderName
        
        # Wait for ledger embedding to finish if it was started
        if ledgerEmbeddingTask:
            try:
                await ledgerEmbeddingTask
                await objRetrainer.MasterLedgerDB()
                logEvent(logger, "[mainRetrain] Master Ledger Embedding Finished (in parallel).", "info")
            except Exception as e:
                logEvent(logger, f"[mainRetrain] Error in ledger embedding task: {traceback.format_exc()}", "error")

        try:
            logEvent(logger, "[mainRetrain] Starting inserting Data in Database.", "info")
            await objRetrainer.dbInsertion()
            logEvent(logger, "[mainRetrain] Completed inserting Data in Database.", "info")
        except Exception as e:
            logEvent(logger, f"[mainRetrain] Error in dbInsertion: {traceback.format_exc()}", "error")
        
        async for session in get_db_session():
                await batch_insert_logs(session)
        
        logEvent(logger, "[mainRetrain] Re-training completed successfully.", "info")
        
        strDate = datetime.now().strftime("%d-%m-%Y %H:%M:%S")
        strSystemInfo = f" | System: {platform.node()}"
        
        floatPrevModelAccuracy, floatPrevModelPrecision = await objRetrainer.getModelMetricsFromDB(
            strPrevModelName=strPrevModelName,
            strPrevEncoderName=strPrevEncoderName,
            )
        
        # ✅ Final success email body
        
        strEmailBody = f"""
        <html>
        <head>
            <style>
                body {{
                    font-family: Arial, sans-serif;
                    background-color: #f9f9f9;
                    padding: 20px;
                    color: #333;
                }}
                .container {{
                    max-width: 700px;
                    margin: auto;
                    background-color: #ffffff;
                    padding: 20px;
                    border-radius: 10px;
                    box-shadow: 0 2px 8px rgba(0,0,0,0.1);
                }}
                .header {{
                    border-bottom: 2px solid #003654;
                    padding-bottom: 10px;
                    margin-bottom: 20px;
                }}
                .header h2 {{
                    color: #003654;
                    margin: 0;
                }}
                .metrics {{
                    background-color: #f1f8ff;
                    padding: 15px;
                    border-radius: 8px;
                }}
                .metrics p {{
                    margin: 5px 0;
                }}
                .highlight {{
                    font-weight: bold;
                    color: #003654;
                }}
                .success {{
                    color: green;
                }}
                .failure {{
                    color: red;
                }}
                .footer {{
                    border-top: 1px solid #ddd;
                    margin-top: 30px;
                    padding-top: 10px;
                    font-size: 13px;
                    color: #999;
                    text-align: center;
                }}
            </style>
        </head>
        <body>
            <div class="container">
                <div class="header">
                    <h2>Bank Statement - Retraining Report for {strCompanyName} - {strBankKey}</h2>
                    <p>Date: <b>{strDate}</b>{strSystemInfo}</p>
                </div>

                <div class="metrics">
                    <p>✅ <span class="highlight">Retraining Completed</span></p>
                    
                    <br>
                    
                    <p>📌 Prediction Comparison with Reference: 
                        {"<span class='success'>Matched ✅</span>" if objRetrainer.bMatched else "<span class='failure'>Did NOT Match ❌</span>"}</p>
                    
                    <br>
                    
                    <p>📊 Previous Model: <b>{strPrevModelName}</b></p>
                    <p>📊 Previous Encoder: <b>{strPrevEncoderName}</b></p>
                    <p>🧠 Previous Model Accuracy: <b>{floatPrevModelAccuracy:.4f}</b></p>
                    <p>🎯 Previous Model Precision: <b>{floatPrevModelPrecision:.4f}</b></p>
                    
                    <br>
                    
                    <p>📈 New Model: <b>{strNewModelName}</b></p>
                    <p>📈 New Encoder: <b>{strNewEncoderName}</b></p>
                    <p>🧠 Model Accuracy: <b>{objRetrainer.floatAccuracy:.4f}</b></p>
                    <p>🎯 Model Precision: <b>{objRetrainer.floatPrecision:.4f}</b></p>

                    <br>
                    
                    <p>🧪 Is new model integrated : 
                    {"<span class='success'>Yes ✅</span>" if objRetrainer.bShouldUpdateConfig else "<span class='failure'>No ❌</span>"}</p>
            
                    <p>Reason: {"The new model performs same or outperform the previous model (with buffer of 5%)" if objRetrainer.bShouldUpdateConfig else "The new model could not perform same or outperform the previous model (with buffer of 5%)"}</p>
                </div>
        """

        if bLedgerEmbeddings == 1:
            strEmailBody += f"""
                <div class="metrics" style="margin-top: 20px;">
                    <p>📘 Ledger Embeddings Enabled:</p>
                    <p>🔹 Numpy File: <b>{objRetrainer.strLedgerNpyName}</b></p>
                    <p>🔹 Encoder File: <b>{objRetrainer.strLedgerEncoderFileName}</b></p>
                </div>
            """

        strEmailBody += """
                <div class="footer">
                    <p>Regards,<br><b>AccuVelocity Team</b></p>
                </div>
            </div>
        </body>
        </html>
        """
        
        objRetrainer.sendZohoMail(
            strSubject=f"✅ Retraining Success for {strCompanyName} - {strBankName}",
            strBody=strEmailBody
        )

    except Exception as e:
        strTraceback = traceback.format_exc()
        logEvent(logger, f"Error in mainRetrain => {strTraceback}", "error")
        strEmailBody = f"""
        <html>
        <head>
            <style>
                body {{
                    font-family: Arial, sans-serif;
                    background-color: #f9f9f9;
                    padding: 20px;
                    color: #333;
                }}
                .container {{
                    max-width: 700px;
                    margin: auto;
                    background-color: #ffffff;
                    padding: 20px;
                    border-radius: 10px;
                    box-shadow: 0 2px 8px rgba(0,0,0,0.1);
                }}
                .header {{
                    border-bottom: 2px solid #003654;
                    padding-bottom: 10px;
                    margin-bottom: 20px;
                }}
                .header h2 {{
                    color: #003654;
                    margin: 0;
                }}
                .metrics {{
                    background-color: #f1f8ff;
                    padding: 15px;
                    border-radius: 8px;
                }}
                .metrics p {{
                    margin: 5px 0;
                }}
                .highlight {{
                    font-weight: bold;
                    color: #003654;
                }}
                .failure {{
                    color: red;
                }}
                .footer {{
                    border-top: 1px solid #ddd;
                    margin-top: 30px;
                    padding-top: 10px;
                    font-size: 13px;
                    color: #999;
                    text-align: center;
                }}
            </style>
        </head>
        <body>
            <div class="container">
                <div class="header">
                    <h2>Bank Statement - Retraining Failed for {strCompanyName} - {strBankKey}</h2>
                    <p>Date: <b>{strDate}</b>{strSystemInfo}</p>
                </div>

                <div class="metrics">
                    <p>❌ <span class="highlight">Retraining Failed</span></p>
                    
                    <br>
                    
                    <p>📌 Error Traceback:</p>
                    <p><pre>{strTraceback}</pre></p>

                    <br>
                    
                    <p>We encountered an error during the retraining process. Please check the error details and take necessary actions to resolve the issue.</p>
                </div>

                <div class="footer">
                    <p>Regards,<br><b>AccuVelocity Team</b></p>
                </div>
            </div>
        </body>
        </html>
        """

        objRetrainer.sendZohoMail(
            strSubject=f"❌ Retraining Failed for {strCompanyName} - {strBankName}",
            strBody=strEmailBody
        )



if __name__ == "__main__":
    try:
        strCompanyName = "gwalia"
        strBankName = "BOB"

        dataDir = rf".\data\{strCompanyName}\{strBankName}\initial_training_files"
        retrainDataDir = rf".\data\{strCompanyName}\{strBankName}\retrain_files"
        modelsDir = rf".\data\{strCompanyName}\{strBankName}\ml_models"
        encoderDir = rf".\data\{strCompanyName}\{strBankName}\ledger_data"
        embeddingDir = rf".\data\{strCompanyName}\{strBankName}\embeddings"

        asyncio.run(
            mainRetrain(
                strCompanyName=strCompanyName,
                strBankKey=strBankName,
                strDataDir=dataDir,
                strRetrainDataDir=retrainDataDir,
                strModelsDir=modelsDir,
                strEncoderDir=encoderDir,
                strEmbeddingDir=embeddingDir,
                bLedgerEmbeddings=0,
                bTest=False,
                bDebug=True
            )
        )

        

    except Exception as objException:
        strTraceback = traceback.format_exc()
        logEvent(logger, f"[mainRetrain] Error occurred during retraining: {strTraceback}", "error")