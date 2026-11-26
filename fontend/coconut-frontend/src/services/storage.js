const HISTORY_KEY='coconut-task3-upload-history';
const FEEDBACK_KEY='coconut-task3-feedback';
function get(key){try{return JSON.parse(localStorage.getItem(key) || '[]');}catch{return [];}}
function add(key,record){const records=get(key);records.unshift(record);localStorage.setItem(key,JSON.stringify(records));}
export const getHistory=()=>get(HISTORY_KEY);
export const saveHistory=(record)=>add(HISTORY_KEY,record);
export const getFeedback=()=>get(FEEDBACK_KEY);
export const saveFeedback=(record)=>add(FEEDBACK_KEY,record);
