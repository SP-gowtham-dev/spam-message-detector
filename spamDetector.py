import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

mail_data = pd.read_csv("spam.csv")




print(mail_data.head())
print("total number of messages: ", mail_data.shape[0])
print("Column names: ",mail_data.columns.to_list() )


print(mail_data['Category'].value_counts())
print(mail_data.isnull().sum())
print("Duplicate messages" ,mail_data.duplicated(subset='Message').sum())
print("Percent of spam emails ", (mail_data['Category'] == 'spam').mean()*100)

mail_data = mail_data.dropna(subset= ['Message', 'Category'])

conflicts = mail_data.groupby('Message')['Category'].nunique()
conflicting_messages = conflicts[conflicts > 1]
mail_data = mail_data[
    ~mail_data['Message'].isin(conflicting_messages.index)
]

mail_data = mail_data.drop_duplicates(subset='Message',ignore_index= True)


print("Total number of messages after cleaning", mail_data.shape[0])
#changing spam and ham to 1 and 0
mail_data["Category"] = mail_data["Category"].map({"ham":0,"spam":1})

#create new columns
mail_data['Message_Length'] = mail_data['Message'].str.len()
mail_data['Word_Count'] = mail_data['Message'].str.split().str.len()
mail_data['Exclamation_Count'] = mail_data['Message'].str.count('!')
print(mail_data.head())


print("Average character length for spam mail", mail_data[mail_data['Category'] == 1]['Message_Length'].mean())
print("Average character length for ham mail", mail_data[mail_data['Category'] == 0]['Message_Length'].mean())
print("Average word count for spam mail", mail_data[mail_data['Category'] == 1]['Word_Count'].mean())
print("Average word count for ham mail", mail_data[mail_data['Category'] == 0]['Word_Count'].mean())
print("Average exclamation count for spam mail", mail_data[mail_data['Category'] == 1]['Exclamation_Count'].mean())
print("Average exclamation count for ham mail", mail_data[mail_data['Category'] == 0]['Exclamation_Count'].mean())
print("Percent of spam messages after cleaning", (mail_data['Category'] == 1).mean()*100)



spam_count = (mail_data['Category'] == 1).sum()
ham_count = (mail_data['Category'] == 0).sum()

plt.bar(['ham','spam'], [ham_count,spam_count], color = ['blue','red'])

#plt.show()

ham_length = mail_data[mail_data['Category'] == 0]['Message_Length']
spam_length = mail_data[mail_data['Category'] == 1]['Message_Length']

plt.hist(ham_length,bins=50,alpha=0.5,color='blue',label="ham message length")
plt.hist(spam_length,bins=50,alpha = 0.5, color='red', label= "spam message length")

#plt.show()


ham_word = mail_data[mail_data['Category'] == 0]['Word_Count'].mean()
spam_word = mail_data[mail_data['Category'] == 1]['Word_Count'].mean()

plt.bar(["ham word count", "spam word count"],[ham_word,spam_word],color = ["blue","red"])
#plt.show()

y = mail_data['Category']
X = mail_data['Message']

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

print("Training messages: ", len(X_train))
print("Training labels: ", len(y_train))
print("Testing messages: ", len(X_test))
print("Testing labels: ", len(y_test))

print("Number of spam messages in training", (y_train==1).sum())
print("Number of ham messages in training", (y_train==0).sum())
print("Number of spam messages in testing", (y_test==1).sum())
print("Number of ham messages in testing", (y_test==0).sum())
print("Percent of spam in training", (y_train==1).mean()*100)
print("Percent of spam in testing", (y_test==1).mean()*100)


print("Baseline prediction percent", (y_test==0).mean()*100)

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer


vectorizer = CountVectorizer()

X_train_bow = vectorizer.fit_transform(X_train)
X_test_bow = vectorizer.transform(X_test)

print(len(vectorizer.get_feature_names_out()))
print(X_train_bow.shape)
print(X_test_bow[0].toarray())

Tfidf_Vectorizer = TfidfVectorizer()

X_train_Tfidf = Tfidf_Vectorizer.fit_transform(X_train)
X_test_Tfidf = Tfidf_Vectorizer.transform(X_test)

print(len(Tfidf_Vectorizer.get_feature_names_out()))
print(X_train_Tfidf.shape)
print(X_test_Tfidf[0].toarray())

from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score

model_bow = MultinomialNB(alpha=1.0)
model_bow.fit(X_train_bow,y_train)

y_pred_bow = model_bow.predict(X_test_bow)

accuracy = accuracy_score(y_test,y_pred_bow)

print("Model accuracy: ", accuracy *100)

from sklearn.pipeline import Pipeline
pipeline = Pipeline([("vectorizer" , CountVectorizer()),
                     ("model", LogisticRegression(max_iter=1000))])

pipeline.fit(X_train,y_train)
predict = pipeline.predict(["Claim your free prize tommorow"])


'''

message = ("You won a free prize")

vectorize_message = vectorizer.transform([message])
message_predict = model_bow.predict(vectorize_message)

if message_predict[0] == 1:
    print("Spam")
else:
    print("Ham")
'''
model_Tfidf = MultinomialNB(alpha=1.0)
model_Tfidf.fit(X_train_Tfidf,y_train)

y_pred_Tfidf = model_Tfidf.predict(X_test_Tfidf)



from sklearn.metrics import confusion_matrix

cm_bow = confusion_matrix(y_test, y_pred_bow, labels=[0,1])
print("bow ", cm_bow)

cm_Tfidf = confusion_matrix(y_test,y_pred_Tfidf,labels=[0,1])
print("Tfidf", cm_Tfidf)

from sklearn.metrics import classification_report

cr_bow = classification_report(y_test,y_pred_bow,labels=[0,1],target_names=["Ham","Spam"])
print("bow", cr_bow)

cr_Tfidf = classification_report(y_test,y_pred_Tfidf,labels=[0,1],target_names=["Ham","Spam"])
print("Tfidf", cr_Tfidf)


results = pd.DataFrame({"Messages": X_test, "Actual" : y_test, "Prediction" : y_pred_bow})

incorrect_predictions = results[results["Actual"] != results["Prediction"]]
#print(incorrect_predictions.head(10))




model_logistic_bow = LogisticRegression(max_iter=1000)
model_logistic_bow.fit(X_train_bow,y_train)

y_pred_logistic_bow = model_logistic_bow.predict(X_test_bow)


model_logistic_Tfidf = LogisticRegression(max_iter=1000)
model_logistic_Tfidf.fit(X_train_Tfidf,y_train)

y_pred_logistic_Tfidf = model_logistic_Tfidf.predict(X_test_Tfidf)

print(classification_report(y_test,y_pred_logistic_bow,labels=[0,1],target_names=["Ham","Spam"]))
print(classification_report(y_test,y_pred_logistic_Tfidf,labels=[0,1],target_names=["Ham","Spam"]))

print(model_logistic_bow.coef_[0,vectorizer.vocabulary_["free"]])
print(model_logistic_bow.intercept_)

weights = pd.DataFrame({"Word": vectorizer.get_feature_names_out(), 
                        "Weight" : model_logistic_bow.coef_[0]})

print(weights.nlargest(10,"Weight"))
print(weights.nsmallest(10,"Weight"))

from sklearn.model_selection import cross_val_score
from sklearn.model_selection import StratifiedKFold

cv = StratifiedKFold(n_splits= 5, shuffle= True, random_state= 42)

scores = cross_val_score(pipeline,X_train,y_train,cv=cv,scoring="f1")

print("Individual scores: ", scores)
print("Average f1 score:", scores.mean())
print("Standard deviation: ", scores.std())

nb_pipeline = Pipeline([("vectorizer" , CountVectorizer()),
                        ("model" , MultinomialNB())])

nb_pipeline.fit(X_train,y_train)
#nb_predict = nb_pipeline.predict(X_test)

param_grid = {"vectorizer" : [CountVectorizer(), TfidfVectorizer()],
              "model__C" : [0.1,1,10],
              "model__class_weight": [None,"balanced"],
              "vectorizer__ngram_range": [(1,1),(1,2),(1,3)],
              "vectorizer__min_df":[1,2]}


nb_param_grid = {"vectorizer" : [CountVectorizer(), TfidfVectorizer()],
                 "vectorizer__ngram_range" : [(1,1),(1,2),(1,3)],
                 "vectorizer__min_df" : [1,2],
                 "model__alpha" : [0.01,0.1,0.5,1,2]}
from sklearn.model_selection import GridSearchCV

scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1"
}

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid= param_grid,
    scoring= scoring,
    refit= "f1",
    cv = cv,
    n_jobs= -1,
    verbose= 1
)


nb_grid_search = GridSearchCV(
    estimator=nb_pipeline,
    param_grid=nb_param_grid,
    scoring=scoring,
    refit="f1",
    cv=cv,
    n_jobs=-1,
    verbose=1
)
nb_grid_search.fit(X_train,y_train)
nb_best_model = nb_grid_search.best_estimator_
nb_optimized_predictions = nb_grid_search.predict(X_test)

grid_search.fit(X_train,y_train)

print("Best parameters ", grid_search.best_params_)
print("Best validation f1 score", grid_search.best_score_)

best_model = grid_search.best_estimator_
optimized_predictions = best_model.predict(X_test)

print(classification_report(
    y_test,
    optimized_predictions,
    target_names=["Ham","Spam"]
))

grid_results = pd.DataFrame(grid_search.cv_results_)

print(grid_results[[
    "mean_test_accuracy",
    "mean_test_precision",
    "mean_test_recall",
    "mean_test_f1",
    "rank_test_f1"
]].sort_values("rank_test_f1").head(10))

def evaluate_model(name,actual,predictions):
    return{
        "Model":name,
        "Accuracy": accuracy_score(actual,predictions),
        "Precision": precision_score(actual,predictions,zero_division=0),
        "Recall": recall_score(actual,predictions,zero_division=0),
        "F1 score": f1_score(actual,predictions,zero_division=0)

    }


comparison = pd.DataFrame([
    evaluate_model("NB + BoW",y_test,y_pred_bow),

    evaluate_model("NB + Tf-idf", y_test, y_pred_Tfidf),

    evaluate_model("LR + BoW", y_test, y_pred_logistic_bow),

    evaluate_model("LR + Tf-idf", y_test, y_pred_logistic_Tfidf),

    evaluate_model("Optimized LR", y_test, optimized_predictions),

    evaluate_model("Optimized NB", y_test, nb_optimized_predictions)
])

print(comparison.round(4))

import joblib

joblib.dump(best_model,"best_model.pkl")
joblib.dump(nb_best_model,"nb_best_model.pkl")


#print(classification_report(y_test,y_pred_logistic_bow,labels=[0,1],target_names=["Ham","Spam"]))

'''
plt.bar(["ham length","spam length"], [ham_length,spam_length], color = ["blue",  "red"])
plt.show()

ham_exclamation = (mail_data[mail_data['Category'] == 0]['Exclamation_Count']).mean()
spam_exclamation = (mail_data[mail_data['Category'] == 1]['Exclamation_Count']).mean()

plt.bar(["ham exclamation", 'spam exclamation'], [ham_exclamation,spam_exclamation], color= ["blue","red"])
plt.show()
'''