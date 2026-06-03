import os
import json
import logging
import traceback
from typing import Any, Dict

from loggingUtils import setupLogging, logEvent

# STR_CONFIG_BANK_STATEMENT_PATH = os.path.abspath(os.path.join("config", "configBankStatement.json"))
# STR_CONFIG_COMPANY_PATH = os.path.abspath(os.path.join("config", "configCompanyV2.json"))

STR_CONFIG_BANK_STATEMENT_PATH = r".\config\configBankStatement.json"
STR_CONFIG_COMPANY_PATH = r".\config\configCompanyV2.json"

logger = setupLogging(r"logs\main.log", "ConfigLogger")
class CConfigReader:
    '''
    Purpose : Provides methods to read configuration files 
            so that changes/additions only require editing the config.
    '''
    @staticmethod
    def _MSReadConfig(strFilePath: str) -> Dict[str, Any]:
        '''
        Purpose : Reads a JSON configuration file and returns its contents as a dictionary.

        Inputs  : strFilePath : Path to the configuration file.
        Output  : Dict containing the config key-value pairs.
        '''
        try:
            if not os.path.exists(strFilePath):
                logEvent(logger, f"Configuration file '{strFilePath}' does not exist.", "error")
                raise FileNotFoundError(f"Configuration file '{strFilePath}' does not exist.")

            fileExtension = os.path.splitext(strFilePath)[-1].lower()
            if fileExtension == ".json":
                with open(strFilePath, 'r') as f:
                    dictConfig = json.load(f)
                #logEvent(logger, f"Loaded configuration from '{strFilePath}'.", "info")
                return dictConfig
            else:
                logEvent(logger, f"Unsupported configuration file format: {fileExtension}", "error")
                raise ValueError(f"Unsupported configuration file format: {fileExtension}")

        except Exception as e:
            logEvent(logger, "An error occurred while reading the configuration.", "error")
            logEvent(logger, traceback.format_exc(), "error")
            raise e  # re-raise for higher-level handling
    
    @staticmethod
    def MSReadConfigBankStatement() -> Dict[str, Any]:
        '''
        Purpose : Reads the bank statement configuration (configBankStatement.json).

        Example : 
            dictConfigBank = CConfigReader.MSReadConfigBankStatement()
        '''
        try:
            #logEvent(logger, "Reading Bank Statement Configuration.", "info")
            return CConfigReader._MSReadConfig(STR_CONFIG_BANK_STATEMENT_PATH)
        except Exception as e:
            logEvent(logger, "Failed to read Bank Statement Configuration.", "error")
            logEvent(logger, traceback.format_exc(), "error")
            return {}

    
    @staticmethod
    def MSReadConfigCompany() -> Dict[str, Any]:
        '''
        Purpose : Reads the company configuration (configCompanyV2.json).

        Example : 
            dictConfigCompany = CConfigReader.MSReadConfigCompany()
        '''
        try:
            #logEvent(logger, "Reading Company Configuration.", "info")
            return CConfigReader._MSReadConfig(STR_CONFIG_COMPANY_PATH)
        except Exception as e:
            logEvent(logger, "Failed to read Company Configuration.", "error")
            logEvent(logger, traceback.format_exc(), "error")
            return {}

    @staticmethod
    def save_config(dictConfig: dict, strFilePath: str = STR_CONFIG_COMPANY_PATH) -> None:
        """
        Saves a given configuration dictionary to the specified JSON file.

        Inputs:
            dictConfig : Dictionary to save
            strFilePath : Path to the config JSON file (defaults to STR_CONFIG_COMPANY_PATH)
        """
        try:
            with open(strFilePath, "w", encoding="utf-8") as f:
                json.dump(dictConfig, f, indent=4)
            logEvent(logger, f"Configuration saved successfully to: {strFilePath}", "info")
        except Exception as e:
            tb = traceback.format_exc()
            logEvent(logger, f"Error saving config to {strFilePath}: {tb}", "error")



