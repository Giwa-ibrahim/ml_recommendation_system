# Import all the necessary libraries
import zipfile
from pathlib import Path
from timeit import default_timer as timer

import numpy as np 
import pandas as pd 
import csv
import datetime as dt
# settings
pd.options.display.max_rows = 100
pd.options.display.max_columns = None
# Remove warnings
import warnings
warnings.filterwarnings("ignore")


### We obtained the datasets from Kaggle and they are in zip format. 
# The link to download: (https://www.kaggle.com/competitions/santander-product-recommendation/data)


#Extract the data
def extract_zip_file(zip_path, extract_to):
    """
    Extracts a zip file to the specified directory.
    If the directory doesn't exist, it will be created.
    """
    if extract_to.is_dir():
        print(f"{extract_to} directory already exists.")
    else:
        print(f"{extract_to} directory not found. Creating and extracting...")
        extract_to.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            print(f"Extracting {zip_path.name}...")
            zip_ref.extractall(extract_to)
        print(f"Extraction of {zip_path.name} complete.")

# Define paths for train and test zip files and their extract folders

zip_folder_path = Path("zip_data")  # Path to the zip files folder
train_zip_path = zip_folder_path / "train_ver2.csv.zip"  # Path for train zip file
test_zip_path = zip_folder_path / "test_ver2.csv.zip"  # Path for test zip file

# Define the path for extracting data (original_data folder)
train_extract_file = Path("original_data/train_data")
test_extract_file = Path("original_data/test_data")

# Extract both datasets
extract_zip_file(train_zip_path, train_extract_file)
extract_zip_file(test_zip_path, test_extract_file)


#Load training data
file_path= r"original_data/train_data/train_ver2.csv"
train = pd.read_csv(file_path, nrows=1e4)
train.head()

#Load testing data
file_path= r"original_data/test_data/test_ver2.csv"
test = pd.read_csv(file_path, nrows=1e4)
test.head()

print(f"\nTrain shape before cleaning: {train.shape}")
print(f"Test shape before cleaning: {test.shape}\n")


### Data cleaning process
# 1. Rename the Columns
col_names = {
    "fecha_dato": "datetime_used", "ncodpers": "cust_id", "ind_empleado": "emp_index",
    "pais_residencia": "residence","sexo": "sex", "fecha_alta": "first_date",
    "ind_nuevo": "new_cust", "antiguedad": "seniority", "indrel": "is_primary",
    "ult_fec_cli_1t": "last_primary_date", "indrel_1mes": "cust_type", "tiprel_1mes": "cust_rel_type",
    "indresi": "residence_index", "indext": "foreigner_index", "conyuemp": "spouse_index",
    "canal_entrada": "channel", "indfall": "deceased_index",
    "tipodom": "address_type", "cod_prov": "province", "nomprov": "province_name",
    "ind_actividad_cliente": "active_index", "renta": "income","segmento": "segment",

    # Product-related columns renamed for clarity
    "ind_ahor_fin_ult1": "savings_account", "ind_aval_fin_ult1": "guarantee_service",           # e.g., collateral or guarantor services
    "ind_cco_fin_ult1": "current_account", "ind_cder_fin_ult1": "investment_account",          # e.g., for stocks or bonds
    "ind_cno_fin_ult1": "salary_account",  "ind_ctju_fin_ult1": "teen_account",                # e.g., for teenagers or youth accounts
    "ind_ctma_fin_ult1": "basic_savings_account", "ind_ctop_fin_ult1": "standard_savings_account",    
    "ind_ctpp_fin_ult1": "premium_savings_account", "ind_deco_fin_ult1": "fixed_deposit_short",         
    "ind_deme_fin_ult1": "fixed_deposit_medium", "ind_dela_fin_ult1": "fixed_deposit_long",
    "ind_ecue_fin_ult1": "digital_wallet", "ind_fond_fin_ult1": "mutual_fund",
    "ind_hip_fin_ult1": "mortgage_loan", "ind_plan_fin_ult1": "retirement_plan",             
    "ind_pres_fin_ult1": "personal_loan", "ind_reca_fin_ult1": "tax_payment",
    "ind_tjcr_fin_ult1": "credit_card", "ind_valo_fin_ult1": "investment_products",         
    "ind_viv_fin_ult1": "housing_loan", "ind_nomina_ult1": "salary_credit",
    "ind_nom_pens_ult1": "pension_account", "ind_recibo_ult1": "utility_payment"
    }


train.rename(col_names, axis = 1, inplace = True)
test.rename(col_names, axis = 1, inplace = True)


# 2. Data Type Conversion
# Convert the train features into their intuitive types
train.age = pd.to_numeric(train.age, errors='coerce')
train.income = pd.to_numeric(train.income, errors='coerce')
train.seniority = pd.to_numeric(train.seniority, errors='coerce')
train.first_date = pd.to_datetime(train.first_date, errors = 'coerce')
train['datetime_used'] = pd.to_datetime(train['datetime_used'])

# Convert the test features into their intuitive types
test.age = pd.to_numeric(test.age, errors='coerce')
test.income = pd.to_numeric(test.income, errors='coerce')
test.seniority = pd.to_numeric(test.seniority, errors='coerce')
test.first_date = pd.to_datetime(test.first_date, errors = 'coerce')

test['datetime_used'] = pd.to_datetime(test['datetime_used'])

# 3. Missing values imputation

# For features with missing values percentage < 10%, use the most common factor level to impute
cols = ['emp_index','residence','sex','first_date','new_cust','is_primary',"cust_type","cust_rel_type",
       "province","province_name","active_index","channel","segment"]

for i in cols:
    train.loc[train[i].isnull(), i] = train[i].value_counts().index[0]
    test.loc[test[i].isnull(), i] = test[i].value_counts().index[0]
    
# For features with missing value accounts for over 10%, impute their missing values based on the mean at different dimensions
# For Income, impute the missing values using the medians of Customer Segment and Province
train['income'].fillna(train['income'].mean(), inplace = True)
test['income'].fillna(test['income'].mean(), inplace = True)

# For Age, impute the missing values using the medians of Customer Segment and Province
train['age'].fillna(train.groupby(['segment','province'])['age'].transform('median'), inplace = True)
test['age'].fillna(test.groupby(['segment','province'])['age'].transform('median'), inplace = True)

## Feature Engineering
# 1. Age group: group the age for lifestages: young, adult, senior, elder
age_group = [0, 20, 45, 65, 100]
age_labels = ['young', 'adult', 'senior', 'elder']

train['age_grouped'] = pd.cut(train.age, bins = age_group, labels = age_labels)
test['age_grouped'] = pd.cut(test.age, bins = age_group, labels = age_labels)

# 2. Income Group: group the incomes at Low, Ordinary, Median-high and High classes at (real case may be more complex)
train_income_group = [0, np.nanpercentile(train['income'], 25), np.nanpercentile(train['income'], 50), np.nanpercentile(train['income'], 75), np.nanpercentile(train['income'], 100)]
test_income_group = [0, np.nanpercentile(test['income'], 25), np.nanpercentile(test['income'], 50), np.nanpercentile(test['income'], 75), np.nanpercentile(test['income'], 100)]
income_labels = ['Low','Ordinary','Median-high','High']

train['income_grouped'] = pd.cut(train['income'], train_income_group, labels = income_labels)
test['income_grouped'] = pd.cut(test['income'], test_income_group, labels = income_labels)


#3. Change all column values to english format for readability
# A. Change values in the 'sex' column to H for M (Male) and V for F (Female) respectively
train['sex'] = train['sex'].replace({'H': 'M', 'V': 'F'})
test['sex'] = test['sex'].replace({'H': 'M', 'V': 'F'})

# B. Update 'cust_rel_type' with all known mappings
train['cust_rel_type'] = train['cust_rel_type'].replace({'A': 'Active', 'I': 'Inactive', 'P': 'Passive'})
test['cust_rel_type'] = test['cust_rel_type'].replace({'A': 'Active', 'I': 'Inactive', 'P': 'Passive'})

# C. Change values in the 'foreigner_index' column from S to Y (Yes)
train['foreigner_index'] = train['foreigner_index'].replace({'S': 'Y'})
test['foreigner_index'] = test['foreigner_index'].replace({'S': 'Y'})

# D. Change values in the 'residence_index' column from S to Y (Yes)
train['residence_index'] = train['residence_index'].replace({'S': 'Y'})
test['residence_index'] = test['residence_index'].replace({'S': 'Y'})

# E. Change values in the 'segment' column
replace_segment = {'01 - TOP':'high school diploma','02 - PARTICULARES':'bachelor degree','03 - UNIVERSITARIO':'advanced degree'}
train['segment'] = train['segment'].replace(replace_segment)
test['segment'] = test['segment'].replace(replace_segment)

# F. Change the 'is_primary' column which means Customer type: Primary or Former Primary
customer_type_map = {1: 'Priority',99: 'Standard'}
train['is_primary'] = train['is_primary'].replace(customer_type_map)
test['is_primary'] = test['is_primary'].replace(customer_type_map)

# Change all values in the 'residence' column to 'NG' for Nigeria
train['residence'] = 'NG'
test['residence'] = 'NG'

#Customer acquisition channel 
channel_dict = {'KFC': 'Open New Branches', 'KAT': 'Display Ads', 'KHM': 'Open New Branches',
            'KHN': 'Marketing Campaign 1', 'KFA': 'Mobile Apps and Websites',
            'KHO': 'Open New Branches', 'KHL': 'Partnerships', 'RED': 'Paid Search',
            'KHK': 'Email Campaigns', 'KHQ': 'Social Media Campaign', 'KHC': 'Marketing Campaign 2',
            'KHE': 'Community Events', 'KAZ': 'Marketing Campaign 3', 'KHP': 'Referral Programs',
            'KHD': 'Branch', 'KHS': 'Branch', 'KHF': 'Branch', 'KAG': 'Branch',
            'KBZ': 'Branch', '007': 'Branch', 'KAF': 'Branch', '013': 'Branch',
            'KCK': 'Branch', 'KCB': 'Branch', 'KAY': 'Branch', 'KCC': 'Branch',
            'KAB': 'Branch', 'KAH': 'Branch', 'KAA': 'Branch', 'KEY': 'Branch',
            'KAS': 'Branch', 'KBW': 'Branch', 'KFL': 'Branch', 'KFF': 'Branch',
            'KAQ': 'Branch', 'KFD': 'Branch', 'KCI': 'Branch', 'KFP': 'Branch',
            'KAJ': 'Branch', 'KAR': 'Branch', 'KAW': 'Community Events',
            'KCH': 'Community Events', 'KAE': 'Community Events'
            }

train['channel'] = train['channel'].replace(channel_dict)
test['channel'] = test['channel'].replace(channel_dict)

# Change values in the 'province_name' column to Nigerian equivalents
province_name_dict = {
            'MADRID': 'Lagos', 'BARCELONA': 'Abuja', 'VALENCIA': 'Port Harcourt',
            'SEVILLA': 'Kano', 'CORUÑA, A': 'Ibadan', 'MURCIA': 'Benin City',
            'MALAGA': 'Enugu', 'ZARAGOZA': 'Ilorin', 'ALICANTE': 'Abeokuta',
            'CADIZ': 'Jos', 'PONTEVEDRA': 'Uyo', 'ASTURIAS': 'Owerri',
            'VALLADOLID': 'Akure', 'PALMAS, LAS': 'Calabar', 'BADAJOZ': 'Makurdi',
            'BIZKAIA': 'Yola', 'TOLEDO': 'Katsina', 'GRANADA': 'Zaria',
            'SALAMANCA': 'Warri', 'CANTABRIA': 'Minna', 'CORDOBA': 'Asaba',
            'CACERES': 'Osogbo', 'BALEARS, ILLES': 'Ado Ekiti', 'HUELVA': 'Bauchi',
            'CIUDAD REAL': 'Jalingo', 'ALBACETE': 'Birnin Kebbi', 'CASTELLON': 'Lokoja',
            'TARRAGONA': 'Damaturu', 'BURGOS': 'Gombe', 'GIRONA': 'Sokoto',
            'NAVARRA': 'Gusau', 'RIOJA, LA': 'Abakaliki', 'LUGO': 'Ile-Ife',
            'OURENSE': 'Ikorodu', 'LEON': 'Oshogbo', 'LERIDA': 'Onitsha',
            'GIPUZKOA': 'Nsukka', 'SANTA CRUZ DE TENERIFE': 'Aba', 'GUADALAJARA': 'Epe',
            'JAEN': 'Keffi', 'ALMERIA': 'Iseyin', 'CUENCA': 'Ogbomoso',
            'ZAMORA': 'Okene', 'PALENCIA': 'Ijebu Ode', 'SEGOVIA': 'Sapele',
            'HUESCA': 'Mubi', 'AVILA': 'Gwagwalada', 'ALAVA': 'Bida',
            'TERUEL': 'Ikare', 'SORIA': 'Iwo', 'MELILLA': 'Shaki', 'CEUTA': 'Owo'
            } 

train['province_name'] = train['province_name'].replace(province_name_dict)
test['province_name'] = test['province_name'].replace(province_name_dict)


## Drop Outliers and Unnecessary Columns
## The Outliers are 'last_primary_date' and 'spouse_index' columns but others are not necessary for the analysis

columns_to_drop= ['last_primary_date','spouse_index','seniority', 'address_type','age', 'income',
                 'first_date', 'emp_index', 'residence', 'province', 'deceased_index', 'residence_index', 'foreigner_index']    
train.drop(columns_to_drop, axis = 1, inplace = True)
test.drop(columns_to_drop, axis = 1, inplace = True)

# Reorder the train columns
def reorder_train_columns(df):
    cols = df.columns.tolist()
    new_cols = cols[:8] + ['age_grouped', 'income_grouped'] + [col for col in cols if col not in cols[:8] + ['age_grouped', 'income_grouped']]
    return df[new_cols]

train = reorder_train_columns(train)

print(f"Train shape after cleaning: {train.shape}")
print(f"Test shape after cleaning: {test.shape}\n")

# Saving the cleaned data to 'cleaned_data' folder
cleaned_data_folder = Path("cleaned_data")
cleaned_data_folder.mkdir(parents=True, exist_ok=True)

train_cleaned_path = cleaned_data_folder / "train_cleaned.csv"
test_cleaned_path = cleaned_data_folder / "test_cleaned.csv"

train.to_csv(train_cleaned_path, index = False)
test.to_csv(test_cleaned_path, index = False)
print("Data cleaning completed and saved as train_cleaned.csv and test_cleaned.csv")
