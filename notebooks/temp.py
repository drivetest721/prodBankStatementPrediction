import sys
import pandas as pd
import numpy as np
pd.set_option('display.max_rows', 4)
import pickle
import os
import json
print(os.getcwd())
sys.path.append(r"C:\Users\Harshil\Desktop\IMP\prodBankStatementPrediction\helpers")
import data_utils

async def runFunctionInAsync(func, *args, **kwargs):
    embeddings = await func(*args, **kwargs)
    return pd.DataFrame(embeddings)



os.chdir(r"C:\Users\Harshil\Desktop\IMP\prodBankStatementPrediction")
strConfigPath = r"config\config.json" 

strCompanyName = "test_parag_traders"
strBankName = "icici_1"
with open(strConfigPath, 'r') as dictF:
    dictConfig = json.load(dictF)
strEncoderPath = dictConfig["models"][strCompanyName][strBankName]["encoder"]
with open(strEncoderPath, 'rb') as file: 
    objEncoderModel = pickle.load(file) 
objEncoderModel.classes_



strRetrainingPath = r"C:\Users\Harshil\Desktop\IMP\prodBankStatementPrediction\data\test_parag_traders\icici_1\initial_training_files\initial_training_files\JulyToDec"
listFilesToProcess = os.listdir(strRetrainingPath)
dfTransactionsSet2 = pd.DataFrame()


file = listFilesToProcess[0]



dfTransactionTemp = pd.DataFrame()
dfTransactionTemp = data_utils.load_data(strRetrainingPath+os.sep+file, sheet_name="Sheet0", skiprows=16)
dfTransactionTemp.dropna(subset=["Transaction Remarks", "Tally Ledger"], inplace=True)
dfTransactionTemp = dfTransactionTemp

# Removing transactions with ledger as "(as per details)""
dfTransactionTemp = dfTransactionTemp[dfTransactionTemp["Tally Ledger"] != "(as per details)"]
dfTransactionTempWithEmbeddingsAndEncodings = data_utils.preprocess_icici(dfTransactions=dfTransactionTemp, bPrepareTrueData=True, strCompanyName="test_parag_traders", 
                                                                       strBankName="icici_1")
dfTransactionsSet2_1 = dfTransactionTempWithEmbeddingsAndEncodings
print(dfTransactionsSet2_1)