# project.py


import pandas as pd
import numpy as np
from pathlib import Path

import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
pd.options.plotting.backend = 'plotly'

from IPython.display import display

# DSC 80 preferred styles
pio.templates["dsc80"] = go.layout.Template(
    layout=dict(
        margin=dict(l=30, r=30, t=30, b=30),
        autosize=True,
        width=600,
        height=400,
        xaxis=dict(showgrid=True),
        yaxis=dict(showgrid=True),
        title=dict(x=0.5, xanchor="center"),
    )
)
pio.templates.default = "simple_white+dsc80"
import warnings
warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------
# QUESTION 1
# ---------------------------------------------------------------------


def clean_loans(loans):
    df = loans.copy() # dont directly append changes to main df

    df['issue_d'] = pd.to_datetime(df['issue_d'], format='%b-%Y') # change column issued to pd datetime
    
    df['term'] = df['term'].apply(lambda x: int(x.split()[0])) # apply split, fetch only int component

    df['emp_title'] = df['emp_title'].str.strip().str.lower() # remvoe spaces, lowercase
    df['emp_title'] = df['emp_title'].replace({'rn': 'registered nurse'}) # replace only RN key with registered nurse values

    df['term_end'] = df.apply(lambda row: row['issue_d'] + pd.DateOffset(months=row['term']), axis=1)
    ## add the pandas date to the time of loan started, and add term using pd.dateoffset

    return df


# ---------------------------------------------------------------------
# QUESTION 2
# ---------------------------------------------------------------------

def correlations(df, pairs):
    results = {} # dict key val pair for idx name , then corr ans
    for col1, col2 in pairs: # enum col 1 col 2 in set
        if col1 == 'fico_range_high':
            col1 = 'fico_range_low'
        if col2 == 'fico_range_high':
            col2 = 'fico_rangelow' # check for fico range high being used in set
        corr = df[col1].corr(df[col2]) # correlation coef
        idx = f"r_{col1}_{col2}"
        results[idx] = corr
    return pd.Series(results) # return as pd series


# ---------------------------------------------------------------------
# QUESTION 3
# ---------------------------------------------------------------------

def create_boxplot(loans):
    df = loans.copy()
    bins = [580, 670, 740, 800, 850] # hardcoded bins values
    labels = ["[580, 670)", "[670, 740)", "[740, 800)", "[800, 850)"] # labels for bin ranges (upper bound exclusive)
    df['fico_bin'] = pd.cut(loans['fico_range_low'], bins=bins, labels=labels, right=False) # create column for bins
    df['fico_bin'] = df['fico_bin'].astype(str) # change fico bin to str type

    fig = px.box(
        df,
        x="fico_bin", # qual
        y="int_rate", # quant
        color="term",
        color_discrete_map={36: "purple", 60: "gold"},
        category_orders={"fico_bin": labels, "term": [36, 60]}, # fix orders for temr and fico bin
        labels={
            "fico_bin": "Credit Score Range",
            "int_rate": "Interest Rate (%)",
            "term": "Loan Length (Months)"
        },
        title="Interest Rate vs. Credit Score"
    )

    return fig

# ---------------------------------------------------------------------
# QUESTION 4
# ---------------------------------------------------------------------


def ps_test(loans, N):
    with_ps = loans[loans['desc'].notnull()]['int_rate'] # partition into 2 groups to find test stat
    no_ps = loans[loans['desc'].isnull()]['int_rate']
    
    observed_diff = with_ps.mean() - no_ps.mean() # observed statistic

    combined = np.concatenate([with_ps, no_ps])

    differences = np.array([])

    for i in range(N):
        np.random.shuffle(combined) # permutation test
        perm_with_ps = combined[:len(with_ps)] # slice up to num of vals WITH ps
        perm_without_ps = combined[len(with_ps):] # slice including val len ps
        diff = np.mean(perm_with_ps) - np.mean(perm_without_ps) # sample observed diff
        differences = np.append(differences, diff) # append
    
    p_val = np.mean(differences >= observed_diff)
    return p_val




def missingness_mechanism():

    return 2
    
def argument_for_nmar():
    '''
    Put your justification here in this multi-line string.
    Make sure to return your string!
    '''
    return "P value test proved with <0.05, that there IS a difference in interest rates being associated with or without a PS. Personal statement missingness can be correlated to interest rates, as they could provide an explanation to the missingness. A lower interest rate probably proves a lack of personal statment. Definetely not MCAR or else the P value would have been near the observed statistic for the perm test."

# ---------------------------------------------------------------------
# QUESTION 5
# ---------------------------------------------------------------------


def tax_owed(income, brackets):
    upper_bracket_idx = 0 # see where current upper bracket lies

    for percent, bracket_lower_lim in brackets:
        if income >= bracket_lower_lim:
            upper_bracket_idx += 1 # find upper bracket idx
        else:
            break

    accum_taxes = 0

    for i in range(upper_bracket_idx):
        current_rate, current_lower = brackets[i] # set equal to curr tuple
        if i < upper_bracket_idx - 1:
            next_lower = brackets[i + 1][1] # only need access to next lower bracket
            taxable_income = next_lower - current_lower # diff btwn upper and current bracket if under next bracket
        else:
            taxable_income = income - current_lower # else diff between income and current lower bracket
    
        accum_taxes += taxable_income * current_rate # multiple n add to taxes

    return round(accum_taxes, 2) # round 2 dec places because float


# ---------------------------------------------------------------------
# QUESTION 6
# ---------------------------------------------------------------------


def clean_state_taxes(state_taxes_raw): 

    def drop_empty_rows(df):
        return df.dropna(how='all') # empty rows solved
    
    def clean_state_col(df):
        df["State"] = df["State"].apply(lambda x: np.nan if (type(x) == str) and "(" in x else x) # check if string, rest states are floats?
        df["State"] = df["State"].fillna(method="ffill")
        return df
    
    def clean_rate_col(df):
        df['Rate'] = df['Rate'].astype(str).str.replace("%", "").str.replace("none", "0")
        df['Rate'] = round((df['Rate'].astype(float) / 100), 2)
        return df
    
    def clean_lower_lim(df):
        df['Lower Limit'] = df['Lower Limit'].astype(str).str.replace('$', '0').str.replace(",", "").str.replace('nan', '0')
        df['Lower Limit'] = df['Lower Limit'].astype(int)
        return df
    
    df = state_taxes_raw.pipe(drop_empty_rows).pipe(clean_state_col).pipe(clean_rate_col).pipe(clean_lower_lim)
    return df


# ---------------------------------------------------------------------
# QUESTION 7
# ---------------------------------------------------------------------


def state_brackets(state_taxes):
    df = state_taxes.groupby('State')[['Rate', 'Lower Limit']].apply(lambda df: list(df.itertuples(index=False, name=None))).reset_index()
    # apply(lambda df) to apply function to each group , transforms each groupby df into list of tuples
    df = df.set_index("State").rename(columns={0:'bracket_list'})
    return df
    
def combine_loans_and_state_taxes(loans, state_taxes):
    # Start by loading in the JSON file.
    # state_mapping is a dictionary; use it!
    import json
    state_mapping_path = Path('data') / 'state_mapping.json'
    with open(state_mapping_path, 'r') as f:
        state_mapping = json.load(f)
    

    # Now it's your turn:
    #loans['addr_state'] = loans['addr_state'].map(state_mapping)
    state_taxes_mod = state_brackets(state_taxes).reset_index()
    state_taxes_mod['State'] = state_taxes_mod['State'].map(state_mapping)
    loans_df = loans.rename(columns = {"addr_state": "State"})

    df = loans_df.merge(state_taxes_mod, on='State', how='left')

    return df


# ---------------------------------------------------------------------
# QUESTION 8
# ---------------------------------------------------------------------


def find_disposable_income(loans_with_state_taxes):
    FEDERAL_BRACKETS = [
     (0.1, 0), 
     (0.12, 11000), 
     (0.22, 44725), 
     (0.24, 95375), 
     (0.32, 182100),
     (0.35, 231251),
     (0.37, 578125)
    ]
    def calculate_tax(income, brackets_list):
        tax = 0
        for rate, threshold in sorted(brackets_list, reverse=True):
            if income > threshold:
                tax += rate * (income - threshold)
                income = threshold
        return tax
    df_copy = loans_with_state_taxes.copy()
    df_copy['federal_tax_owed'] = df_copy['annual_inc'].apply(lambda x: calculate_tax(x, FEDERAL_BRACKETS))
    df_copy['state_tax_owed'] = df_copy.apply(lambda row: calculate_tax(row['annual_inc'], row['bracket_list']), axis=1)
    df_copy['disposable_income'] = df_copy['annual_inc'] - df_copy['federal_tax_owed'] - df_copy['state_tax_owed']
    return df_copy

# ---------------------------------------------------------------------
# QUESTION 9
# ---------------------------------------------------------------------


def aggregate_and_combine(loans, keywords, quantitative_column, categorical_column):
    result = {}
    for keyword in keywords:
        keyword_df = loans[loans['emp_title'].str.contains(keyword, na=False)]
        grouped_means = keyword_df.groupby(categorical_column)[quantitative_column].mean() 
        overall_mean = pd.Series({ 'Overall': keyword_df[quantitative_column].mean() })
        column_name = f"{keyword}_mean_{quantitative_column}"
        result[column_name] = pd.concat([grouped_means, overall_mean])
    return pd.DataFrame(result)

# ---------------------------------------------------------------------
# QUESTION 10
# ---------------------------------------------------------------------



def exists_paradox(loans, keywords, quantitative_column, categorical_column):
    df = aggregate_and_combine(loans, keywords, quantitative_column, categorical_column)
    if all(df[f"{keywords[0]}_mean_{quantitative_column}"][:-1] == df[f"{keywords[1]}_mean_{quantitative_column}"][:-1]) or df[f"{keywords[0]}_mean_{quantitative_column}"].iloc[-1] == df[f"{keywords[1]}_mean_{quantitative_column}"][-1]:
        return False
    isGreater = all(df[f"{keywords[0]}_mean_{quantitative_column}"][:-1] > df[f"{keywords[1]}_mean_{quantitative_column}"][:-1])
    isOverall = df[f"{keywords[0]}_mean_{quantitative_column}"].iloc[-1] > df[f"{keywords[1]}_mean_{quantitative_column}"][-1]
    return bool(isGreater != isOverall)
    
def paradox_example(loans):
    return {
        'loans': loans,
        'keywords': ['teacher', 'mechanic'], 
        'quantitative_column': 'dti', 
        'categorical_column': 'loan_status'  
    }

